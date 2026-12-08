# busqueda de factores potenciales...
# Realizamos un análisis cualitativo de los posibles factores para diferentes activos

# Detro del notebook de apt realizamos un análisis mas profundo el cual retomaremos bajo un nuevo sistema dinámico de codigo usando yahoo finance el cual nos permitirá hacer simulaciones y encontrar de manera más rapida nuestos factores

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_yahoo_timeseries(
    tickers,
    from_date="2024-01-01",
    to_date=None,
    price_col="Close",
    returns=True,
    log_returns=True,
    auto_adjust=True
):
    """
    Descarga datos desde Yahoo Finance y grafica:
    
    1. Rendimientos diarios
    2. O precios de cierre
    
    Parámetros:
    -----------
    tickers : list
        Lista de tickers Yahoo Finance.
        Ejemplo:
        ["AAPL", "GCARSOA1.MX", "^MXX"]

    from_date : str
        Fecha inicial.

    to_date : str
        Fecha final.

    price_col : str
        Columna de precio.
        Normalmente "Close".

    returns : bool
        True  -> grafica rendimientos
        False -> grafica precios

    log_returns : bool
        Solo aplica si returns=True

        True  -> rendimientos logarítmicos
        False -> rendimientos simples

    auto_adjust : bool
        Ajustar por dividendos/splits.
    """

    # --------------------------------------------------------
    # DESCARGA DATOS
    # --------------------------------------------------------

    data = yf.download(
        tickers=tickers,
        start=from_date,
        end=to_date,
        auto_adjust=auto_adjust,
        progress=False
    )

    prices = data[price_col].copy()

    # Si solo hay un ticker
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.dropna(how="all")

    # --------------------------------------------------------
    # CALCULAR RETURNS O USAR PRECIOS
    # --------------------------------------------------------

    if returns:

        if log_returns:

            series_to_plot = np.log(prices / prices.shift(1))

            title = "Logarithmic Daily Returns"
            ylabel = "Log Return"

        else:

            series_to_plot = prices.pct_change()

            title = "Simple Daily Returns"
            ylabel = "Simple Return"

        series_to_plot = series_to_plot.dropna(how="all")

    else:

        series_to_plot = prices / prices.iloc[0] * 100
    
        title = "Normalized Closing Prices"
        ylabel = "Price Index Base 100"

    # --------------------------------------------------------
    # PLOT
    # --------------------------------------------------------

    plt.figure(figsize=(12, 6))

    for ticker in series_to_plot.columns:

        plt.plot(
            series_to_plot.index,
            series_to_plot[ticker],
            label=ticker
        )

    if returns:
        plt.axhline(0, linewidth=1)

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)

    plt.grid(True)
    plt.legend()

    plt.show()

    return series_to_plot

nvda_ecosystem = [
    # Core AI
    "NVDA","AMD","AVGO","MRVL","MU","TSM","ARM","QCOM","INTC",

    # Foundry
    "ASML","AMAT","LRCX","KLAC","AXTI","AMKR",

    # Networking
    "ANET","CSCO","CIEN","FN","LITE","COHR",

    # Datacenter
    "EQIX","DLR","VRT","ETN","SMCI",

    # Hyperscalers
    "MSFT","AMZN","GOOGL","META","ORCL",

    # Energy
    "CEG","VST","SMR","TLN",

    # ETFs
    "SMH","SOXX","QQQ","XLK","VGT","BOTZ",

    # Macro
    "^GSPC","^IXIC","^SOX","^TNX","DX-Y.NYB","^VIX"
]

nvda_core_ai = [
    "NVDA",     # NVIDIA
    "AMD",      # AMD
    "AVGO",     # Broadcom
    "MRVL",     # Marvell
    "ARM",      # ARM Holdings
    "TSM",      # TSMC
]

core_ai = [
    "NVDA",
    "AMD",
    "AVGO",
    "MRVL",
    "MU",
    "TSM",
    "ASML",
    "ARM",
    "QCOM",
    "INTC",
    "AMAT",
    "LRCX",
    "KLAC"
]

memory_ai = [
    "NVDA",
    "MU",
    "000660.KS",
    "005930.KS"
]

foundry = [
    "TSM",
    "ASML",
    "AMAT",
    "LRCX",
    "KLAC",
    "AXTI",
    "AMKR"
]

networking_ai = [
    "NVDA",
    "ANET",
    "CSCO",
    "MRVL",
    "CIEN",
    "FN",
    "LITE",
    "COHR"
]

returns_log = plot_yahoo_timeseries(
    tickers= networking_ai, # ["AAPL", "GCARSOA1.MX", "^MXX"],
    from_date="2026-01-01",
    to_date="2026-05-19",
    returns=False,
    log_returns=True)

datacenter = [
    "NVDA",
    "EQIX",
    "DLR",
    "VRT", # APROVECHAMIENTO DE VRT MAS NO HAY UNA CORRELACION DIRECTA, CON SU CAIDA NVDA APROVECHA Y SE RECUPERA PARA MANTENERSE, CUANDO SUBE MUCHO NVDA RESBALA PERO SIGUE SU RITMO
    "ETN",
    "SMCI"
]

hyperscalers = [
    "MSFT",
    "AMZN",
    "GOOGL",
    "META",
    "ORCL"
] # NO SIRVIÓ

energy_ai = [
    "CEG",
    "VST",
    "SMR",
    "TLN",
    "ETN"
] # NO SIRVIÓ

cooling_power = [
    "NVDA",
    "VRT",
    "ETN", # MAYOR EXPLICACION OBSERVADA EN VRT CON NVDA 
    "SU.PA"
]

returns_log = plot_yahoo_timeseries(
    tickers= cooling_power, # ["AAPL", "GCARSOA1.MX", "^MXX"],
    from_date="2026-01-01",
    to_date="2026-05-19",
    returns=False,
    log_returns=True)

##################
######### GCARSO
##################

gcarso_core = [
    "GCARSOA1.MX",
    "AMX",
    "BIMBOA.MX",
    "WALMEX.MX",
    "FEMSAUBD.MX"
]

gcarso_infra = [
    "GCARSOA1.MX",
    "ICA.MX",
    "PINFRA.MX",
    "IDEALB-1.MX",
    "CEMEXCPO.MX",
    "GCC.MX"
]

gcarso_materials = [
    "GCARSOA1.MX",
    "GMEXICOB.MX",
    "PE&OLES.MX",
    "CEMEXCPO.MX",
    "X.MX",   # si tienes ADR/local
    "FCX"
]

gcarso_energy = [
    "GCARSOA1.MX",
    "VISTA",
    "PBR",
    "XOM",
    "SLB",
    "HAL"
]

returns_log = plot_yahoo_timeseries(
    tickers= gcarso_energy, # ["AAPL", "GCARSOA1.MX", "^MXX"],
    from_date="2026-01-01",
    to_date="2026-05-19",
    returns=False,
    log_returns=True)

gcarso_retail = [
    "GCARSOA1.MX",
    "GSANBORB-1.MX",
    "WALMEX.MX",
    "LIVEPOLC-1.MX",
    "FEMSAUBD.MX", ###KEY FOR FORECAST THE PRICE OF THE OTHER TICKERS
    "CHEDRAUIB.MX"
]

gcarso_telecom = [
    "GCARSOA1.MX",
    "AMX",
    "TMUS",
    "VZ",
    "T",
    "CSCO"
] # INDEPENDIENTES ENTRE ELLOS CON VZ QUIZÁ UNA CORRELACION INVERSA

gcarso_industrial = [
    "GCARSOA1.MX",
    "ALFAA.MX",
    "KOFUBL.MX",
    "VESTA.MX",
    "ETN",
    "HON"
]

gcarso_realestate = [
    "GCARSOA1.MX",
    "VESTA.MX",
    "FUNO11.MX",
    "DANHOS13.MX",
    "FMTY14.MX",
    "FIBRAPL14.MX"
] # DRANHOS12 Y FIBRAPL PODRIAN EXPLICARLO BIEN YA QUE DAN ESE FEELING DE PREDECIR EL PRECIO DE GCARSO

gcarso_macro = [
    "GCARSOA1.MX",
    "^MXX",
    "MXN=X",
    "^TNX",
    "^IRX",
    "CL=F",
    "HG=F",
    "^VIX"
]

gcarso_ecosystem = [

    # Core
    "GCARSOA1.MX","AMX",

    # Infraestructura
    "PINFRA.MX","IDEALB-1.MX","CEMEXCPO.MX","GCC.MX",

    # Materiales
    "GMEXICOB.MX","PE&OLES.MX","FCX",

    # Energía
    "VISTA","PBR","XOM","SLB","HAL",

    # Retail
    "GSANBORB-1.MX","WALMEX.MX","LIVEPOLC-1.MX","FEMSAUBD.MX",

    # Industrial
    "ALFAA.MX","VESTA.MX","ETN","HON",

    # Real estate
    "FUNO11.MX","DANHOS13.MX","FMTY14.MX","FIBRAPL14.MX",

    # ETFs
    "EWW","XLI","XLB","PAVE",

    # Macro
    "^MXX","MXN=X","CL=F","HG=F","^VIX"
]

returns_log = plot_yahoo_timeseries(
    tickers= gcarso_macro, # ["AAPL", "GCARSOA1.MX", "^MXX"],
    from_date="2026-01-01",
    to_date="2026-05-19",
    returns=False,
    log_returns=True)

###### APT CODE
# ============================================================
# APT MULTIFACTORIAL — Portafolio de Inversión
# ============================================================
# Lo que hace este script:
#   1. Descarga CETES 28 días desde la API del SIE de Banxico (tasa libre de riesgo)
#   2. Descarga precios del IPC, tipo de cambio USD/MXN y acciones desde Yahoo Finance
#   3. Construye rendimientos semanales y alinea la tasa libre de riesgo
#   4. Construye los tres factores APT: mercado, FX y tasa
#   5. PRIMERA REGRESIÓN (serie de tiempo): estima las betas por acción
#   6. SEGUNDA REGRESIÓN (corte transversal): estima las lambdas (primas por factor)
#   7. Calcula rendimientos esperados APT y el alpha de cada activo
#   8. Grafica: observado vs. estimado y alpha anual por activo
#   9. Compara contra los resultados del CAPM previo
# ============================================================
#
# Ecuación central del APT (Ross, 1976):
#   E[R_i] = r_f + β1*λ1 + β2*λ2 + ... + βk*λk
#
# Donde:
#   r_f  = tasa libre de riesgo (CETES 28 días)
#   β_j  = sensibilidad del activo al factor j  → primera regresión (serie de tiempo)
#   λ_j  = prima de riesgo del factor j         → segunda regresión (corte transversal)
#
# Diferencia con el CAPM:
#   CAPM usa UN solo factor (el mercado).
#   APT permite MÚLTIPLES factores de riesgo sistemático.
#   Esto reduce el alpha inexplicable y da una visión más granular del riesgo.
# ============================================================


# ------------------------------------------------------------
# 1. LIBRERÍAS
# ------------------------------------------------------------

import requests                          # Llamadas HTTP a la API REST de Banxico
import yfinance as yf                    # Descarga de precios desde Yahoo Finance
import numpy as np                       # Operaciones numéricas: cov, var, mean, log
import pandas as pd                      # DataFrames indexados por fecha (equivale a xts + dplyr en R)
import matplotlib.pyplot as plt          # Gráficas (equivale a ggplot2, pero imperativo)
import matplotlib.ticker as mticker      # Formato de ejes (equivale a scales en R)
from sklearn.linear_model import LinearRegression  # Regresión lineal (equivale a lm() en R)
import statsmodels.api as sm             # Regresión con p-values y estadísticas (equivale a summary(lm()) en R)


# ------------------------------------------------------------
# 2. PARÁMETROS GLOBALES
# ------------------------------------------------------------
# Esta sección concentra todo lo que se puede modificar sin tocar el resto del código.
# En el .Rmd del profesor esto aparece como bloque {r parametros} al inicio.

TOKEN_BANXICO = "ee878065cdc64b207edc54ea9ac5919085e3250705ac0ee569f9f461573cf5ff"

FECHA_INI = "2018-01-01"
FECHA_FIN = "2025-05-03"

# ID de la serie de CETES 28 días en el SIE de Banxico
# Se encuentra en: https://www.banxico.org.mx/SieAPIRest/service/v1/series
ID_CETES = "SF60633"

TICKER_MERCADO = "^MXX"   # IPC de la Bolsa Mexicana de Valores (Yahoo Finance)
TICKER_FX      = "MXN=X"  # Tipo de cambio USD/MXN (Yahoo Finance)

# Tickers del portafolio a analizar
TICKERS = [
    "NFLX.MX",       # Netflix en pesos (cotiza en dólares originalmente → sensible a FX)
    "GFNORTEO.MX",   # Banorte (banco → sensible a tasas de interés)
    "GLD",           # ETF de Oro (baja beta de mercado, cobertura cambiaria)
    "BIMBOA.MX",     # Bimbo (importa insumos en dólares → beta FX posiblemente negativa)
    "GMEXICOB.MX"    # Grupo México (exporta cobre en dólares → se beneficia de depreciación)
]


# ------------------------------------------------------------
# 3. DESCARGA DE LA TASA LIBRE DE RIESGO DESDE BANXICO
# ------------------------------------------------------------
# En el .Rmd: bloque {r rf_banxico}
# En R se usa siebanxicor::getSeriesData() + getSerieDataFrame()
# En Python hacemos la misma llamada REST directamente con requests

def obtener_rf_banxico(token, id_serie, fecha_ini, fecha_fin):
    """
    Descarga la serie de CETES 28 días desde la API REST del SIE de Banxico.
    Convierte la tasa anual a tasa semanal con capitalización compuesta:
        rf_semanal = (1 + rf_anual)^(1/52) - 1
    Regresa un DataFrame con columnas: date (índice), rf_semanal.

    Por qué CETES 28 días?
    - Emitidos por el gobierno federal: riesgo de incumplimiento virtualmente nulo
    - Denominados en pesos, igual que la mayoría de los activos del portafolio
    - Plazo corto: compatible con la frecuencia semanal del análisis
    """

    # Construimos la URL del endpoint del SIE
    # La API devuelve JSON con la estructura: bmx → series → [0] → datos
    url = (
        f"https://www.banxico.org.mx/SieAPIRest/service/v1/series/"
        f"{id_serie}/datos/{fecha_ini}/{fecha_fin}"
    )

    # Petición GET con el token de autenticación en los headers
    # En R: setToken() + getSeriesData() hacen exactamente esto internamente
    respuesta = requests.get(url, headers={"Bmx-Token": token})
    datos_json = respuesta.json()["bmx"]["series"][0]["datos"]

    # Convertimos la lista de dicts {"fecha": "01/01/2018", "dato": "7.25"} a DataFrame
    # En R: getSerieDataFrame() hace esta conversión
    df = pd.DataFrame(datos_json)
    df["date"]     = pd.to_datetime(df["fecha"], format="%d/%m/%Y")
    df["rf_anual"] = pd.to_numeric(df["dato"], errors="coerce") / 100

    df = df.sort_values("date").reset_index(drop=True)

    # Capitalización compuesta semanal: (1 + r_anual)^(1/52) - 1
    # En el .Rmd se usa esta fórmula (capitalización discreta, no continua como en el CAPM previo)
    # La diferencia con log(1 + r)/52 es pequeña pero más correcta para rendimientos discretos
    df["rf_semanal"] = (1 + df["rf_anual"]) ** (1 / 52) - 1

    # Índice por fecha para el merge posterior
    return df[["date", "rf_semanal"]].set_index("date")


rf_df = obtener_rf_banxico(TOKEN_BANXICO, ID_CETES, FECHA_INI, FECHA_FIN)
print("Primeras observaciones de la tasa libre de riesgo semanal:")
print(rf_df.head())


# ------------------------------------------------------------
# 4. DESCARGA DE PRECIOS DESDE YAHOO FINANCE
# ------------------------------------------------------------
# En el .Rmd: bloque {r precios_yahoo}
# En R: getSymbols() + Ad() + do.call(merge, lapply(...))
# En Python: yf.download() descarga todos los tickers de una vez

def obtener_precios_yahoo(ticker_mercado, ticker_fx, tickers, fecha_ini, fecha_fin):
    """
    Descarga precios ajustados del IPC, tipo de cambio y acciones desde Yahoo Finance.
    Los precios ajustados ya incorporan dividendos y splits (equivale a Ad() en R).

    El FX se descarga por separado porque su ticker "MXN=X" tiene el símbolo "="
    que puede causar problemas al descargarlo junto con el resto (mismo manejo que en el .Rmd).

    Aplica na.approx (interpolación lineal) para NAs en medio de la serie
    y elimina NAs al inicio y al final (na.trim).
    """

    # Descargamos mercado + acciones juntos
    # auto_adjust=True equivale a usar Ad() en R: precios ajustados
    simbolos = [ticker_mercado] + tickers
    datos = yf.download(simbolos, start=fecha_ini, end=fecha_fin, auto_adjust=True, progress=False)
    precios = datos["Close"].copy()
    precios = precios.rename(columns={"^MXX": "MERCADO"})

    # FX por separado (equivale al bloque getSymbols(ticker_fx, auto.assign=FALSE) del .Rmd)
    datos_fx = yf.download(ticker_fx, start=fecha_ini, end=fecha_fin, auto_adjust=True, progress=False)
    precios_fx = datos_fx["Close"].copy()
    precios_fx.columns = ["FX"]

    # Unimos todo en un solo DataFrame alineado por fecha
    # En R: merge(precio_mercado, precio_fx, precios_acciones)
    precios = precios.join(precios_fx, how="outer")

    # Interpolación lineal para NAs en medio de la serie
    # En R: na.approx(precios, na.rm = FALSE) — llena huecos internos
    # limit_direction="both" no rellena bordes (equivale a na.rm=FALSE en R)
    precios = precios.interpolate(method="time", limit_direction="forward")

    # Eliminar NAs al inicio y al final (equivale a na.trim() en R)
    precios = precios.dropna()

    # Aviso si alguna serie tiene más de 15% de NAs antes de interpolar
    # En el .Rmd del profesor: if (any(pct_na > 15)) warning(...)
    pct_na = precios.isna().mean() * 100
    series_problematicas = pct_na[pct_na > 15].index.tolist()
    if series_problematicas:
        print(f"ADVERTENCIA: Series con >15% NAs: {series_problematicas}")

    return precios


precios = obtener_precios_yahoo(TICKER_MERCADO, TICKER_FX, TICKERS, FECHA_INI, FECHA_FIN)
print(f"\nRango de fechas: {precios.index[0].date()} a {precios.index[-1].date()}")
print(f"Total de observaciones diarias: {len(precios)}")


# ------------------------------------------------------------
# 5. CONSTRUCCIÓN DE RENDIMIENTOS SEMANALES
# ------------------------------------------------------------
# En el .Rmd: bloque {r rendimientos}
# En R: endpoints(precios, on="weeks") para obtener el último día hábil de cada semana,
#        luego Return.calculate(method="discrete")
#
# En Python usamos resample("W-FRI") que agrupa por semana cerrando los viernes,
# tomamos el último precio disponible de la semana con .last() y calculamos rendimientos discretos.
#
# El .Rmd usa rendimientos DISCRETOS: (P_t / P_{t-1}) - 1
# El CAPM previo usaba log-rendimientos. La diferencia es pequeña pero el APT del .Rmd
# es explícitamente discreto (method="discrete" en Return.calculate).

def calcular_rendimientos_semanales(precios):
    """
    Filtra el último precio hábil de cada semana y calcula rendimientos discretos semana a semana.
    Equivale a endpoints(precios, on="weeks") + Return.calculate(method="discrete") en R.

    Por qué semanal?
    Los CETES se subastan cada martes. Trabajar en frecuencia semanal permite alinear
    los rendimientos de los activos con la tasa libre de riesgo correspondiente.
    """

    # resample("W") agrupa por semana (cierre: domingo); .last() toma el último precio hábil
    # Equivale a endpoints(precios, on="weeks") en R que también toma el último día de la semana
    precios_semanales = precios.resample("W").last()

    # Eliminamos semanas donde algún activo no tiene precio
    precios_semanales = precios_semanales.dropna()

    if len(precios_semanales) < 3:
        raise ValueError("No hay suficientes precios semanales. Revisar descarga o fechas.")

    # Rendimiento discreto: (P_t - P_{t-1}) / P_{t-1} = P_t/P_{t-1} - 1
    # En R: Return.calculate(precios_semanales, method="discrete")
    rend = precios_semanales.pct_change()
    rend = rend.dropna()   # Primera fila siempre es NaN (no tiene período anterior)

    if len(rend) < 2:
        raise ValueError("No hay suficientes rendimientos semanales.")

    return rend


rendimientos = calcular_rendimientos_semanales(precios)
print(f"\nObservaciones semanales de rendimientos: {len(rendimientos)}")


# ------------------------------------------------------------
# 6. ALINEACIÓN ROBUSTA DE LA TASA LIBRE DE RIESGO
# ------------------------------------------------------------
# En el .Rmd: la alineación se hace con merge(rend_semanal, rf_xts, join="outer")
#             + na.locf() para arrastrar la última tasa conocida
#             + conservar solo fechas de los rendimientos
#             + rezagar rf un período (rf_lag = rf del inicio del intervalo)
#
# En Python reproducimos exactamente esa lógica:
#   1. join "outer" para tener el calendario completo
#   2. ffill() para arrastrar la última tasa (equivale a na.locf)
#   3. reindexar a las fechas de los rendimientos
#   4. rezagar rf con shift(1)

def construir_base(rendimientos, rf_df):
    """
    Une rendimientos con la tasa libre de riesgo y aplica lag de 1 período.
    Usamos la rf del inicio de la semana (rf del martes anterior) como en el CAPM previo.

    Lógica de alineación robusta (equivale al bloque {r rendimientos} del .Rmd):
      - join outer: calendario completo con todas las fechas de ambas series
      - ffill (na.locf): arrastra la última tasa conocida hacia adelante
      - reindex a fechas de rendimientos: nos quedamos solo donde tenemos rendimientos
      - shift(1): rf_lag = tasa conocida al INICIO del intervalo de rendimiento
    """

    # join outer: conserva todas las fechas de ambas series
    # En R: merge(rend_semanal, rf_xts, join="outer")
    base = rendimientos.join(rf_df, how="outer")

    # Arrastrar la última tasa conocida hacia adelante para llenar huecos
    # En R: na.locf(calendario_completo$rf, na.rm=FALSE)
    base["rf_semanal"] = base["rf_semanal"].ffill()

    # Conservar solo las fechas donde tenemos rendimientos
    # En R: calendario_completo[index(rend_semanal), ]
    base = base.reindex(rendimientos.index)
    base = base.dropna()

    # Lag de 1 período: usamos la tasa del inicio de la semana
    # En R: dplyr::mutate(rf_lag = dplyr::lag(rf, n=1)) + na.omit()
    base["rf_lag"] = base["rf_semanal"].shift(1)
    base = base.dropna()

    if len(base) < 2:
        raise ValueError("La base final quedó con menos de 2 observaciones.")

    return base


base_df = construir_base(rendimientos, rf_df)

print(f"\nObservaciones semanales finales (con rf alineada): {len(base_df)}")
print("\nPrimeras filas de la base unificada:")
cols_muestra = ["MERCADO", "FX", "NFLX.MX", "GLD", "rf_semanal", "rf_lag"]
print(base_df[cols_muestra].head().round(4))


# ------------------------------------------------------------
# 7. CONSTRUCCIÓN DE LOS FACTORES APT
# ------------------------------------------------------------
# En el .Rmd: bloque {r factores}
# En R: dplyr::mutate() para crear los 3 factores + centrar FX y tasa
#
# Los tres factores elegidos y su justificación:
#
# Factor 1 — Prima de riesgo de mercado (mkt_excess):
#   = Rendimiento del IPC - tasa libre de riesgo
#   Captura el riesgo general del mercado accionario mexicano.
#   Todos los activos tienen alguna exposición a este factor.
#   Es el mismo factor que usamos en el CAPM, pero ahora convive con otros dos.
#
# Factor 2 — Tipo de cambio USD/MXN (fx_factor, centrado):
#   = Rendimiento semanal del FX - media del período
#   Centrado para que represente una "sorpresa" cambiaria (desviación respecto al promedio).
#   NFLX y GLD cotizan en dólares → peso débil sube su valor en pesos (beta_fx positiva).
#   BIMBOA importa insumos en dólares → peso débil encarece costos (beta_fx negativa).
#   GMEXICOB exporta cobre en dólares → se beneficia de depreciación (beta_fx positiva).
#
# Factor 3 — Cambio en tasa libre de riesgo (tasa_factor, centrado):
#   = rf_semanal - rf_lag - media del período
#   Captura movimientos inesperados en la política monetaria de Banxico.
#   GFNORTEO como banco tiene relación directa con las tasas de interés.
#   Banxico subió agresivamente tasas entre 2021-2023: factor especialmente relevante.
#   GLD tiende a reaccionar negativamente porque compite con activos que pagan rendimiento.
#
# Interpretación del centrado:
#   valor = 0  → El factor se movió exactamente lo "normal" en el período
#   valor > 0  → Sorpresa positiva (depreciación mayor a la normal / tasa subió más de lo normal)
#   valor < 0  → Sorpresa negativa (apreciación mayor / tasa bajó más de lo normal)

base_df = base_df.copy()

# Factor 1: exceso de rendimiento del mercado sobre la tasa libre de riesgo
# En R: mutate(mkt_excess = MERCADO - rf_lag)
base_df["mkt_excess"] = base_df["MERCADO"] - base_df["rf_lag"]

# Factor 2: rendimiento del tipo de cambio USD/MXN (sin centrar aún)
# En R: mutate(fx_factor = FX)
base_df["fx_factor"] = base_df["FX"]

# Factor 3: cambio en la tasa libre de riesgo semana a semana
# Mide el movimiento de Banxico entre el inicio y el fin del intervalo
# En R: mutate(tasa_factor = rf - rf_lag)
base_df["tasa_factor"] = base_df["rf_semanal"] - base_df["rf_lag"]

# Centramos FX y tasa restando su media (sorpresas = desviación del promedio)
# En R: mutate(fx_factor = fx_factor - mean(fx_factor, na.rm=TRUE), ...)
base_df["fx_factor"]   = base_df["fx_factor"]   - base_df["fx_factor"].mean()
base_df["tasa_factor"] = base_df["tasa_factor"] - base_df["tasa_factor"].mean()

# Estadísticas descriptivas de los factores (equivale a la tabla kable del .Rmd)
resumen_factores = pd.DataFrame({
    "Factor": ["mkt_excess", "fx_factor", "tasa_factor"],
    "Media":  [base_df["mkt_excess"].mean(),  base_df["fx_factor"].mean(),  base_df["tasa_factor"].mean()],
    "SD":     [base_df["mkt_excess"].std(),   base_df["fx_factor"].std(),   base_df["tasa_factor"].std()]
}).round(5)

print("\nEstadísticas descriptivas de los factores APT:")
print(resumen_factores.to_string(index=False))


# ------------------------------------------------------------
# 8. PRIMERA REGRESIÓN: ESTIMACIÓN DE BETAS (SERIE DE TIEMPO)
# ------------------------------------------------------------
# En el .Rmd: bloque {r primera_regresion}
# En R: lapply(tickers, function(tk) { lm(exceso_i ~ mkt_excess + fx_factor + tasa_factor) })
#        broom::tidy() extrae los coeficientes en formato ordenado
#
# Qué hace esta regresión?
#   Para CADA acción, corremos una regresión en serie de tiempo:
#     (R_i - r_f) = α + β_mkt*mkt_excess + β_fx*fx_factor + β_tasa*tasa_factor + ε
#
#   La variable dependiente es el exceso de rendimiento del activo (rendimiento menos tasa libre).
#   Las variables independientes son los tres factores de riesgo.
#   Los coeficientes (betas) miden la sensibilidad del activo a cada factor.
#
#   β_mkt > 1  → activo más volátil que el mercado (agresivo)
#   β_mkt < 1  → activo menos volátil que el mercado (defensivo)
#   β_fx > 0   → activo se beneficia de la depreciación del peso
#   β_fx < 0   → activo se perjudica con la depreciación (importador)
#   β_tasa > 0 → activo sube cuando suben las tasas
#   β_tasa < 0 → activo baja cuando suben las tasas (compite con deuda)
#
#   R² ajustado: qué porcentaje de la variación del activo explican los 3 factores juntos

def estimar_betas(ticker, base_df):
    """
    Primera regresión (serie de tiempo): estima las betas APT para un ticker.
    Equivale a la función estimar_betas() del .Rmd y al bloque lapply del .Rmd del alumno.

    Usamos statsmodels (sm.OLS) porque nos da p-values y estadísticas completas,
    equivalente a summary(lm()) + broom::tidy() en R.
    """

    # Variable dependiente: exceso de rendimiento del activo i
    # En R: mutate(exceso_i = .data[[tk]] - rf_lag)
    exceso_i = base_df[ticker] - base_df["rf_lag"]

    # Variables independientes: los tres factores APT
    # sm.add_constant() agrega la columna de unos para el intercepto (α)
    # En R: lm(exceso_i ~ mkt_excess + fx_factor + tasa_factor) — el intercepto es automático
    X = sm.add_constant(base_df[["mkt_excess", "fx_factor", "tasa_factor"]])

    # Ajustamos la regresión OLS (Mínimos Cuadrados Ordinarios)
    # En R: modelo <- lm(exceso_i ~ mkt_excess + fx_factor + tasa_factor, data=base_i)
    modelo = sm.OLS(exceso_i, X).fit()

    # Extraemos coeficientes y p-values
    # En R: broom::tidy(modelo) hace exactamente este reshape
    coefs   = modelo.params
    pvalues = modelo.pvalues

    return {
        "ticker":           ticker,
        "beta_mkt":         coefs["mkt_excess"],
        "beta_fx":          coefs["fx_factor"],
        "beta_tasa":        coefs["tasa_factor"],
        "alpha_ts":         coefs["const"],            # Intercepto = alpha de Jensen de la 1ª regresión
        "r2_adj":           modelo.rsquared_adj,       # R² ajustado
        "rendimiento_obs":  base_df[ticker].mean(),    # Rendimiento promedio observado
        "exceso_promedio":  exceso_i.mean(),           # Exceso de rendimiento promedio (será la Y de la 2ª regresión)
        "p_mkt":            pvalues["mkt_excess"],
        "p_fx":             pvalues["fx_factor"],
        "p_tasa":           pvalues["tasa_factor"]
    }


# Aplicamos la función a cada ticker (equivale al lapply del .Rmd)
# for loop explícito en Python para que sea legible (lapply en R es implícito)
resultados_ts_lista = []
for tk in TICKERS:
    resultado = estimar_betas(tk, base_df)
    resultados_ts_lista.append(resultado)

# bind_rows() en R apila la lista de data.frames → pd.DataFrame() de lista de dicts
resultados_ts = pd.DataFrame(resultados_ts_lista)

print("\nBetas estimadas por acción — Primera regresión (serie de tiempo):")
cols_betas = ["ticker", "beta_mkt", "beta_fx", "beta_tasa", "r2_adj", "exceso_promedio"]
print(resultados_ts[cols_betas].round(4).to_string(index=False))

# Tabla de significancia (equivale al bloque {r significancia} del .Rmd)
# Marcamos cada factor como significativo si p-value < 0.05
print("\nSignificancia estadística de los factores (nivel 5%):")
sig = resultados_ts[["ticker"]].copy()
sig["sig_mkt"]  = resultados_ts["p_mkt"].apply(lambda p: "Significativo" if p < 0.05 else "No significativo")
sig["sig_fx"]   = resultados_ts["p_fx"].apply(lambda p: "Significativo" if p < 0.05 else "No significativo")
sig["sig_tasa"] = resultados_ts["p_tasa"].apply(lambda p: "Significativo" if p < 0.05 else "No significativo")
print(sig.to_string(index=False))


# ------------------------------------------------------------
# 9. SEGUNDA REGRESIÓN: ESTIMACIÓN DE LAMBDAS (CORTE TRANSVERSAL)
# ------------------------------------------------------------
# En el .Rmd: bloque {r segunda_regresion}
# En R: lm(exceso_promedio ~ beta_mkt + beta_fx + beta_tasa, data=resultados_ts)
#
# Qué hace esta regresión?
#   Con las betas ya estimadas, hacemos UNA SOLA regresión donde:
#     Variable dependiente:    exceso de rendimiento PROMEDIO de cada activo (un punto por ticker)
#     Variables independientes: las betas estimadas en la primera regresión
#
#   El resultado son las LAMBDAS: cuánto paga el mercado por cada unidad de exposición a cada factor.
#     λ_mkt > 0  → el mercado recompensa el riesgo de mercado (lo esperado)
#     λ_fx > 0   → el mercado recompensa la exposición cambiaria
#     λ_tasa     → el mercado recompensa (o penaliza) la exposición a tasas
#
# LIMITACIÓN IMPORTANTE (mencionada en el .Rmd y en el PDF):
#   Solo tenemos 5 activos → muy pocos grados de libertad para 4 parámetros (intercepto + 3 lambdas).
#   Los p-values serán altos casi siempre. Eso no invalida el análisis,
#   pero obliga a interpretar con cuidado. En la práctica el APT se aplica con 20+ activos.

if len(resultados_ts) < 4:
    raise ValueError("Se necesitan al menos 4 activos para la regresión cross-section.")

# Variable dependiente: exceso promedio observado de cada activo
Y_cs = resultados_ts["exceso_promedio"]

# Variables independientes: las betas estimadas en la primera regresión
# sm.add_constant() agrega el intercepto (λ0, que en la teoría debería ser ≈ 0)
# En R: lm(exceso_promedio ~ beta_mkt + beta_fx + beta_tasa, data=resultados_ts)
X_cs = sm.add_constant(resultados_ts[["beta_mkt", "beta_fx", "beta_tasa"]])

# Ajustamos la regresión cross-section
modelo_cs = sm.OLS(Y_cs, X_cs).fit()

print("\nPrimas de riesgo (lambdas) — Segunda regresión (corte transversal):")
print(modelo_cs.summary().tables[1])  # Tabla de coeficientes con p-values

print(f"\nR² ajustado del modelo cross-section: {modelo_cs.rsquared_adj:.4f}")

# Guardamos los coeficientes como diccionario para usarlos después
# En R: lambdas <- coef(modelo_cs)
lambdas = modelo_cs.params.to_dict()


# ------------------------------------------------------------
# 10. RESULTADOS APT: RENDIMIENTOS ESPERADOS Y ALPHA
# ------------------------------------------------------------
# En el .Rmd: bloque {r resultados_apt}
# En R: resultados_ts |> dplyr::mutate(exceso_apt = lambdas[...] + ..., ...)
#
# Con las betas y lambdas estimadas calculamos el rendimiento que el APT predice:
#   exceso_apt = λ0 + λ_mkt*β_mkt + λ_fx*β_fx + λ_tasa*β_tasa
#   rendimiento_apt = r_f_media + exceso_apt
#   alpha_apt = rendimiento_obs - rendimiento_apt
#
# Luego anualizamos con capitalización compuesta (52 semanas):
#   rendimiento_anual = (1 + rendimiento_semanal)^52 - 1

rf_media = base_df["rf_lag"].mean()   # Tasa libre de riesgo promedio del período

resultados_apt = resultados_ts.copy()

# Rendimiento estimado por el APT (en exceso sobre r_f)
# En R: mutate(exceso_apt = lambdas["(Intercept)"] + lambdas["beta_mkt"]*beta_mkt + ...)
resultados_apt["exceso_apt"] = (
    lambdas["const"]     +
    lambdas["beta_mkt"]  * resultados_apt["beta_mkt"] +
    lambdas["beta_fx"]   * resultados_apt["beta_fx"]  +
    lambdas["beta_tasa"] * resultados_apt["beta_tasa"]
)

# Rendimiento total estimado por APT: r_f + exceso estimado
resultados_apt["rendimiento_apt"] = rf_media + resultados_apt["exceso_apt"]

# Alpha de Jensen APT: diferencia entre observado y estimado
# alpha > 0 → activo rindió MÁS de lo que justifica su riesgo → posible subvaluación
# alpha = 0 → activo correctamente valuado
# alpha < 0 → activo rindió MENOS de lo que justifica su riesgo → posible sobrevaluación
resultados_apt["alpha_apt"] = resultados_apt["rendimiento_obs"] - resultados_apt["rendimiento_apt"]

# Anualización con capitalización compuesta: (1 + r_semanal)^52 - 1
# En R: mutate(rendimiento_obs_anual = (1 + rendimiento_obs)^52 - 1, ...)
resultados_apt["rendimiento_obs_anual"] = (1 + resultados_apt["rendimiento_obs"]) ** 52 - 1
resultados_apt["rendimiento_apt_anual"] = (1 + resultados_apt["rendimiento_apt"]) ** 52 - 1
resultados_apt["alpha_anual"]           = resultados_apt["rendimiento_obs_anual"] - resultados_apt["rendimiento_apt_anual"]

# Ordenar de mayor a menor alpha (los mejores outperformers primero)
# En R: arrange(desc(alpha_apt))
resultados_apt = resultados_apt.sort_values("alpha_apt", ascending=False).reset_index(drop=True)

print("\nResultados APT: rendimientos anualizados y alpha por activo:")
cols_apt = ["ticker", "beta_mkt", "beta_fx", "beta_tasa",
            "rendimiento_obs_anual", "rendimiento_apt_anual", "alpha_anual"]
print(resultados_apt[cols_apt].round(4).to_string(index=False))


# ------------------------------------------------------------
# 11. GRÁFICAS
# ------------------------------------------------------------
# En el .Rmd: bloques {r grafica_obs_vs_apt} y {r grafica_alpha}
# En R: ggplot con geom_abline, geom_segment, geom_point, geom_text
# En Python: matplotlib con ax.plot, ax.scatter, ax.vlines, ax.annotate
#
# GRÁFICA 1: Rendimiento observado vs. estimado por el APT
#   Línea diagonal = referencia perfecta (observado == estimado)
#   Puntos encima de la diagonal = alpha positivo (verde)
#   Puntos debajo = alpha negativo (rojo)
#
# GRÁFICA 2: Alpha anual por activo (barras horizontales)
#   Verde = activos que superaron al modelo (outperformance)
#   Rojo  = activos que quedaron por debajo del modelo (underperformance)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))


# --- GRÁFICA 1: Observado vs. Estimado ---

# Determinar colores por alpha (verde = positivo, rojo = negativo)
colores = ["#2ca25f" if a > 0 else "#e34a33" for a in resultados_apt["alpha_anual"]]

# Línea de referencia 45° (observado = estimado, alpha = 0)
# Equivale a geom_abline(slope=1, intercept=0, linetype="dashed") en ggplot
lim_min = min(resultados_apt["rendimiento_apt_anual"].min(), resultados_apt["rendimiento_obs_anual"].min()) - 0.02
lim_max = max(resultados_apt["rendimiento_apt_anual"].max(), resultados_apt["rendimiento_obs_anual"].max()) + 0.02
ax1.plot([lim_min, lim_max], [lim_min, lim_max],
         color="grey", linestyle="dashed", linewidth=0.9, label="_nolegend_")

# Segmentos verticales desde la diagonal hasta el punto observado (visualiza el alpha)
# Equivale a geom_segment(aes(xend=rendimiento_apt_anual, yend=rendimiento_apt_anual)) en ggplot
for _, fila in resultados_apt.iterrows():
    # iterrows() itera fila por fila — equivale al mapeo interno que hace ggplot para geom_segment
    ax1.vlines(
        x          = fila["rendimiento_apt_anual"],
        ymin       = min(fila["rendimiento_apt_anual"], fila["rendimiento_obs_anual"]),
        ymax       = max(fila["rendimiento_apt_anual"], fila["rendimiento_obs_anual"]),
        linestyles = "dotted",
        colors     = "#2ca25f" if fila["alpha_anual"] > 0 else "#e34a33",
        linewidth  = 0.7
    )

# Puntos de cada activo
# Equivale a geom_point(aes(color = alpha_anual > 0), size=4) en ggplot
ax1.scatter(
    resultados_apt["rendimiento_apt_anual"],
    resultados_apt["rendimiento_obs_anual"],
    c=colores, s=80, zorder=5
)

# Etiquetas de ticker sobre cada punto
# Equivale a geom_text(aes(label=ticker), nudge_y=0.015, fontface="bold") en ggplot
for _, fila in resultados_apt.iterrows():
    ax1.annotate(
        text       = fila["ticker"],
        xy         = (fila["rendimiento_apt_anual"], fila["rendimiento_obs_anual"]),
        xytext     = (0, 8),
        textcoords = "offset points",
        fontsize   = 8,
        fontweight = "bold"
    )

# Formato de ejes como porcentaje con 1 decimal (equivale a percent_format(accuracy=0.1))
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x*100:.1f}%"))
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y*100:.1f}%"))

# Leyenda manual para alpha positivo / negativo
# Equivale a scale_color_manual(values=c("TRUE"="#2ca25f","FALSE"="#e34a33"), labels=...) en ggplot
from matplotlib.patches import Patch
leyenda = [Patch(color="#2ca25f", label="Alpha positivo"),
           Patch(color="#e34a33", label="Alpha negativo")]
ax1.legend(handles=leyenda, loc="lower right", fontsize=9)

ax1.set_title("APT multifactorial: rendimiento observado vs. estimado", fontweight="bold", fontsize=11)
ax1.set_xlabel("Rendimiento estimado por APT (anual)", fontsize=10)
ax1.set_ylabel("Rendimiento observado (anual)", fontsize=10)
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.set_facecolor("white")


# --- GRÁFICA 2: Alpha anual por activo (barras horizontales) ---

# Ordenamos de menor a mayor alpha para que el mejor quede arriba (coord_flip en ggplot invierte)
apt_ordenado = resultados_apt.sort_values("alpha_anual")
colores_bar  = ["#2ca25f" if a > 0 else "#e34a33" for a in apt_ordenado["alpha_anual"]]

# barh() = barras horizontales (equivale a geom_col() + coord_flip() en ggplot)
ax2.barh(apt_ordenado["ticker"], apt_ordenado["alpha_anual"], color=colores_bar)

# Línea vertical en cero (equivale a geom_hline(yintercept=0) en ggplot)
ax2.axvline(x=0, color="black", linewidth=0.7)

# Formato del eje X como porcentaje
ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x*100:.1f}%"))

ax2.set_title("Alpha anual estimado bajo APT", fontweight="bold", fontsize=11)
ax2.set_xlabel("Alpha anual", fontsize=10)
ax2.set_ylabel(None)
ax2.grid(True, linestyle="--", alpha=0.4, axis="x")
ax2.set_facecolor("white")

plt.suptitle("Factores: mercado, tipo de cambio y cambios en tasa libre de riesgo",
             fontsize=10, color="gray", y=1.01)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/apt_graficas.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nGráficas guardadas en apt_graficas.png")


# ------------------------------------------------------------
# 12. COMPARACIÓN CON EL CAPM PREVIO
# ------------------------------------------------------------
# En el .Rmd: bloque {r comparacion_capm}
# En R: left_join() entre resultados_apt y capm_previo (data.frame hardcodeado)
#
# Qué nos dice esta comparación?
#   Si los alphas del APT son MENORES en valor absoluto que los del CAPM:
#     → El APT explica mejor el rendimiento porque los factores de FX y tasa
#       capturan parte del exceso que el CAPM dejaba "inexplicado".
#
#   Si los alphas del APT siguen siendo grandes y del mismo signo:
#     → Hay componentes del rendimiento que los 3 factores no capturan.
#       Puede reflejar características propias de la empresa o que se necesitan más factores.

# Resultados del CAPM previo (hardcodeados tal como en el .Rmd del alumno)
# Nota: el .Rmd los anota como la tarea anterior donde todos resultaron subvaluados
capm_previo = pd.DataFrame({
    "ticker":             ["NFLX.MX", "GMEXICOB.MX", "GFNORTEO.MX", "GLD", "BIMBOA.MX"],
    "beta_capm":          [0.5126, 1.3471, 1.5123, 0.1641, 0.6947],
    "alpha_capm_semanal": [0.004609, 0.002666, 0.002639, 0.000846, 0.000333]
})

# Anualizamos el alpha del CAPM con capitalización compuesta
# En R: mutate(alpha_capm_anual = (1 + alpha_capm_semanal)^52 - 1)
capm_previo["alpha_capm_anual"] = (1 + capm_previo["alpha_capm_semanal"]) ** 52 - 1

# Hacemos el merge con los resultados APT
# En R: left_join(resultados_apt, capm_previo, by="ticker")
comparacion = resultados_apt[["ticker", "alpha_anual"]].rename(columns={"alpha_anual": "alpha_apt_anual"})
comparacion = comparacion.merge(capm_previo[["ticker", "beta_capm", "alpha_capm_anual"]], on="ticker", how="left")

# Diferencia: APT - CAPM (si es negativa → APT explica mejor, alpha se redujo)
comparacion["diferencia"] = comparacion["alpha_apt_anual"] - comparacion["alpha_capm_anual"]

print("\nComparación de alphas: CAPM vs. APT (anualizados):")
print(comparacion[["ticker", "beta_capm", "alpha_capm_anual", "alpha_apt_anual", "diferencia"]].round(4).to_string(index=False))


# ------------------------------------------------------------
# 13. TABLA DE REBALANCEO
# ------------------------------------------------------------
# En el .Rmd: bloque {r tabla_rebalanceo}
# No tiene cálculo, es una tabla interpretativa que resume la estrategia de portafolio
# basada en los resultados del APT:
#   - NFLX.MX:      Incrementar peso  (alpha positivo, beneficio cambiario)
#   - GMEXICOB.MX:  Mantener/incrementar (alta beta FX, ciclo de cobre favorable)
#   - GFNORTEO.MX:  Mantener con cautela (beta de tasa puede jugar en contra con recortes de Banxico)
#   - GLD:          Mantener rol defensivo (beta de mercado casi nula, diversificación)
#   - BIMBOA.MX:    Reducir peso (alpha marginal, beta FX negativa por costos de importación)

rebalanceo = pd.DataFrame({
    "Activo":   ["NFLX.MX", "GMEXICOB.MX", "GFNORTEO.MX", "GLD", "BIMBOA.MX"],
    "Decision": [
        "Incrementar peso",
        "Mantener o incrementar",
        "Mantener con cautela",
        "Mantener rol defensivo",
        "Reducir peso"
    ],
    "Justificacion": [
        "Beta de mercado moderada y exposición positiva al FX. Alpha positivo bajo ambos modelos.",
        "Alta exposición al mercado y al FX positivamente. Ciclo de cobre favorable. Alpha positivo.",
        "Muy sensible a cambios en tasas. Con Banxico bajando tasas su beta de tasa puede jugar en contra.",
        "Beta de mercado muy baja, funciona como cobertura. Beta FX positiva. Aporta diversificación.",
        "Alpha más pequeño bajo APT. Sin compensación suficiente por su riesgo. Capital mejor en NFLX o GMEX."
    ]
})

print("\nPropuesta de rebalanceo del portafolio con base en el APT:")
for _, fila in rebalanceo.iterrows():
    print(f"  {fila['Activo']:15s} | {fila['Decision']:25s} | {fila['Justificacion']}")


# ============================================================
# CONCLUSIONES CLAVE (del .Rmd del alumno)
# ============================================================
#
# 1. El APT DESCOMPONE el riesgo:
#    Ya no hablamos solo de riesgo de mercado. Ahora sabemos qué activos tienen
#    exposición cambiaria, cuáles son sensibles a tasas, etc.
#    Esa es información que el CAPM simplemente no entrega.
#
# 2. Los alphas del APT PUEDEN SER DISTINTOS a los del CAPM:
#    Cuando agregamos FX y tasas como factores, parte del exceso de rendimiento
#    "inexplicado" por el CAPM se vuelve explicable. Confirma que el CAPM era incompleto.
#
# 3. La segunda regresión tiene LIMITACIONES CLARAS:
#    Con solo 5 activos los p-values serán altos casi siempre.
#    No invalida el análisis, pero obliga a interpretar con cuidado.
#    En la práctica el APT se aplica con 20+ activos.
#
# 4. La estrategia de rebalanceo es MÁS MATIZADA que en el CAPM:
#    En el CAPM todos resultaron subvaluados. El APT permite ver qué activos
#    son bien compensados por los riesgos que toman y cuáles no.
#
# 5. El TIPO DE CAMBIO IMPORTA:
#    En un portafolio que mezcla activos en pesos con activos dolarizados (NFLX, GLD),
#    ignorar el riesgo cambiario es una simplificación importante.
#    El APT permite cuantificar esa exposición y tomar decisiones con base en ella.
# ============================================================

# E[R_i] - r_f = λ₀ + λ_mkt·β_mkt + λ_fx·β_fx + λ_tasa·β_tasa 
# ES EL SECOND PASS en donde lambda 0 si el modelo esta bien especificado debe ser cercano a 0

# ============================================================
# FAMA-MacBETH TWO-PASS REGRESSION
# ============================================================
# Referencia: Fama, E. F. & MacBeth, J. D. (1973).
#   "Risk, Return, and Equilibrium: Empirical Tests"
#   Journal of Political Economy, 81(3), 607-636.
#
# ¿Qué hace este script?
#   Implementa el procedimiento de dos pasos (two-pass) de Fama-MacBeth
#   para estimar las primas de riesgo (λ) de un modelo APT multifactorial.
#
# ¿En qué se diferencia del APT two-pass "simple" del script anterior?
#
#   SCRIPT APT ANTERIOR          │  FAMA-MacBETH (este script)
#   ─────────────────────────────┼──────────────────────────────────────────
#   1er pass: igual              │  1er pass: igual (betas por serie de tiempo)
#   2do pass: UNA sola regresión │  2do pass: UNA REGRESIÓN POR PERÍODO
#             con los promedios  │            (semana a semana) → luego se
#             de cada activo     │            promedian los coeficientes
#   Errores estándar: OLS clásico│  Errores estándar: se calculan sobre la
#   (subestimados porque ignoran │  DISTRIBUCIÓN TEMPORAL de los λ estimados
#   la correlación entre activos)│  (honestos: reflejan la variabilidad real)
#
# ¿Cuál es la misión del two-pass?
#   Primer pass  → estimar BETAS (sensibilidad de cada activo a cada factor)
#   Segundo pass → estimar LAMBDAS (prima de riesgo que el mercado paga por
#                  cada unidad de exposición a cada factor)
#
# Ecuación del modelo:
#   E[R_i] - r_f = λ0 + λ_mkt*β_mkt + λ_fx*β_fx + λ_tasa*β_tasa + ε_i
#
#   Donde:
#     λ0          = intercepto libre (debería ser ≈ 0 si el modelo está bien
#                   especificado; si es distinto de cero hay mispricing sistemático
#                   no capturado por los factores)
#     λ_mkt       = prima de riesgo de mercado (lo que el mercado paga por β_mkt)
#     λ_fx        = prima de riesgo cambiaria
#     λ_tasa      = prima de riesgo por exposición a tasas
#
# Nota sobre el intercepto y r_f:
#   En el CAPM puro: E[R_i] = r_f + β*(E[R_M] - r_f)
#     → el intercepto TEÓRICO es r_f
#   En Fama-MacBeth: se trabaja con EXCESOS (R_i - r_f), entonces λ0 debería = 0
#   El paper original de Fama-MacBeth NO restringe λ0 = 0; lo deja libre.
#   Si λ0 ≠ 0 es evidencia de que el modelo está incompleto o mal especificado.
# ============================================================


# ------------------------------------------------------------
# 1. LIBRERÍAS
# ------------------------------------------------------------

import requests
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import statsmodels.api as sm
from scipy import stats          # Para t-test de los lambdas promedio


# ------------------------------------------------------------
# 2. PARÁMETROS GLOBALES
# ------------------------------------------------------------

TOKEN_BANXICO  = "ee878065cdc64b207edc54ea9ac5919085e3250705ac0ee569f9f461573cf5ff"
FECHA_INI      = "2018-01-01"
FECHA_FIN      = "2025-05-03"
ID_CETES       = "SF60633"
TICKER_MERCADO = "^MXX"
TICKER_FX      = "MXN=X"

TICKERS = [
    "NFLX.MX",
    "GFNORTEO.MX",
    "GLD",
    "BIMBOA.MX",
    "GMEXICOB.MX"
]

# Tamaño de la ventana para el primer pass (en semanas)
# Con cuántas semanas estimamos las betas de cada activo
# Fama-MacBeth original usó ~60 meses; aquí usamos 52 semanas (1 año)
# Ventana más corta = betas más reactivas pero más ruidosas
# Ventana más larga = betas más estables pero menos sensibles a cambios de régimen
VENTANA_BETAS = 52


# ------------------------------------------------------------
# 3. FUNCIONES DE DESCARGA
# ------------------------------------------------------------
# Idénticas al script APT anterior — se reutilizan sin cambios.
# Ver comentarios detallados en apt_multifactorial.py secciones 3 y 4.

def obtener_rf_banxico(token, id_serie, fecha_ini, fecha_fin):
    url = (
        f"https://www.banxico.org.mx/SieAPIRest/service/v1/series/"
        f"{id_serie}/datos/{fecha_ini}/{fecha_fin}"
    )
    respuesta  = requests.get(url, headers={"Bmx-Token": token})
    datos_json = respuesta.json()["bmx"]["series"][0]["datos"]
    df = pd.DataFrame(datos_json)
    df["date"]      = pd.to_datetime(df["fecha"], format="%d/%m/%Y")
    df["rf_anual"]  = pd.to_numeric(df["dato"], errors="coerce") / 100
    df              = df.sort_values("date").reset_index(drop=True)
    df["rf_semanal"] = (1 + df["rf_anual"]) ** (1 / 52) - 1
    return df[["date", "rf_semanal"]].set_index("date")


def obtener_precios_yahoo(ticker_mercado, ticker_fx, tickers, fecha_ini, fecha_fin):
    simbolos = [ticker_mercado] + tickers
    datos    = yf.download(simbolos, start=fecha_ini, end=fecha_fin, auto_adjust=True, progress=False)
    precios  = datos["Close"].copy().rename(columns={"^MXX": "MERCADO"})

    datos_fx  = yf.download(ticker_fx, start=fecha_ini, end=fecha_fin, auto_adjust=True, progress=False)
    precios_fx = datos_fx["Close"].copy()
    precios_fx.columns = ["FX"]

    precios = precios.join(precios_fx, how="outer")
    precios = precios.interpolate(method="time", limit_direction="forward").dropna()
    return precios


def calcular_rendimientos_semanales(precios):
    # resample("W").last() → último precio hábil de cada semana
    precios_semanales = precios.resample("W").last().dropna()
    rend = precios_semanales.pct_change().dropna()
    return rend


def construir_base(rendimientos, rf_df):
    # join outer + ffill + reindex → alineación robusta de la tasa libre de riesgo
    base             = rendimientos.join(rf_df, how="outer")
    base["rf_semanal"] = base["rf_semanal"].ffill()
    base             = base.reindex(rendimientos.index).dropna()
    base["rf_lag"]   = base["rf_semanal"].shift(1)
    return base.dropna()


def construir_factores(base_df):
    """
    Construye los tres factores APT y los centra.
    Factor 1 — mkt_excess:  exceso del mercado sobre r_f
    Factor 2 — fx_factor:   rendimiento del USD/MXN, centrado (sorpresa cambiaria)
    Factor 3 — tasa_factor: cambio en la tasa libre de riesgo, centrado (sorpresa monetaria)
    """
    df = base_df.copy()
    df["mkt_excess"]  = df["MERCADO"]    - df["rf_lag"]
    df["fx_factor"]   = df["FX"]
    df["tasa_factor"] = df["rf_semanal"] - df["rf_lag"]
    # Centrado: media = 0 → cada valor es la SORPRESA respecto al promedio del período
    df["fx_factor"]   -= df["fx_factor"].mean()
    df["tasa_factor"] -= df["tasa_factor"].mean()
    return df


# ------------------------------------------------------------
# 4. DESCARGA Y PREPARACIÓN DE DATOS
# ------------------------------------------------------------

print("Descargando datos...")
rf_df       = obtener_rf_banxico(TOKEN_BANXICO, ID_CETES, FECHA_INI, FECHA_FIN)
precios     = obtener_precios_yahoo(TICKER_MERCADO, TICKER_FX, TICKERS, FECHA_INI, FECHA_FIN)
rendimientos = calcular_rendimientos_semanales(precios)
base_df     = construir_base(rendimientos, rf_df)
base_df     = construir_factores(base_df)

print(f"Observaciones semanales disponibles: {len(base_df)}")
print(f"Períodos para el segundo pass: {len(base_df) - VENTANA_BETAS}")


# ============================================================
# PRIMER PASS — ESTIMACIÓN DE BETAS (serie de tiempo)
# ============================================================
# En Fama-MacBeth el primer pass es idéntico al APT two-pass simple:
#   Para cada activo i, regresamos su exceso de rendimiento sobre los factores
#   usando TODA la muestra (betas fijas para todos los períodos).
#
#   (R_i,t - r_f,t) = α_i + β_mkt,i*F_mkt,t + β_fx,i*F_fx,t + β_tasa,i*F_tasa,t + ε_i,t
#
# Resultado: un vector de betas por activo → [β_mkt, β_fx, β_tasa]
#
# VARIANTE OPCIONAL: betas rodantes (rolling betas)
#   En lugar de usar toda la muestra, se puede estimar las betas en una ventana
#   móvil de VENTANA_BETAS semanas. Esto captura cambios en la sensibilidad del activo
#   a lo largo del tiempo (ej. GFNORTEO puede volverse más sensible a tasas en 2022
#   que en 2018). Se implementa en la sección de betas rodantes al final.
# ============================================================

print("\n" + "="*60)
print("PRIMER PASS: Estimación de betas (serie de tiempo)")
print("="*60)


def estimar_betas_full(ticker, base_df):
    """
    Estima las betas de un activo usando TODA la muestra (betas fijas).
    Equivale exactamente al primer pass del script APT anterior.
    """
    exceso_i = base_df[ticker] - base_df["rf_lag"]
    X        = sm.add_constant(base_df[["mkt_excess", "fx_factor", "tasa_factor"]])
    modelo   = sm.OLS(exceso_i, X).fit()
    coefs    = modelo.params

    return {
        "ticker":          ticker,
        "beta_mkt":        coefs["mkt_excess"],
        "beta_fx":         coefs["fx_factor"],
        "beta_tasa":       coefs["tasa_factor"],
        "alpha_ts":        coefs["const"],
        "r2_adj":          modelo.rsquared_adj,
        "rendimiento_obs": base_df[ticker].mean(),
        "exceso_promedio": exceso_i.mean(),
        "p_mkt":           modelo.pvalues["mkt_excess"],
        "p_fx":            modelo.pvalues["fx_factor"],
        "p_tasa":          modelo.pvalues["tasa_factor"]
    }


# Aplicamos a todos los tickers
betas_fijas = pd.DataFrame([estimar_betas_full(tk, base_df) for tk in TICKERS])

print("\nBetas estimadas (muestra completa):")
print(betas_fijas[["ticker", "beta_mkt", "beta_fx", "beta_tasa", "r2_adj"]].round(4).to_string(index=False))


# ============================================================
# SEGUNDO PASS — FAMA-MacBETH PURO
# ============================================================
# AQUÍ está la diferencia clave respecto al APT two-pass simple.
#
# APT simple:
#   → Una sola regresión cross-section usando los PROMEDIOS de cada activo
#   → Y = [exceso_promedio_activo_1, ..., exceso_promedio_activo_N]
#   → Una regresión, un juego de lambdas
#
# FAMA-MacBETH (este bloque):
#   → En CADA período t corremos una regresión cross-section:
#       exceso_i,t = λ0,t + λ_mkt,t*β_mkt,i + λ_fx,t*β_fx,i + λ_tasa,t*β_tasa,i + ε_i,t
#     donde la Y varía (es el exceso de cada activo en ESE período)
#     pero las X son FIJAS (las betas estimadas en el primer pass)
#
#   → Resultado: una serie temporal de lambdas → [λ_mkt,1, λ_mkt,2, ..., λ_mkt,T]
#
#   → El lambda final es el PROMEDIO de esa serie:
#       λ_mkt = (1/T) * Σ λ_mkt,t
#
#   → El error estándar se calcula sobre la DESVIACIÓN ESTÁNDAR de esa serie:
#       SE(λ_mkt) = std(λ_mkt,t) / sqrt(T)
#     Esto es el aporte metodológico central de Fama-MacBeth:
#     los errores reflejan la variabilidad real de las primas a lo largo del tiempo,
#     no la correlación entre los residuos cross-section (que OLS ignora).
#
#   → El t-statistic = λ_promedio / SE(λ)
#     Si |t| > 1.96 → el factor es significativo al 5%
#
# Intuición económica:
#   Cada semana el mercado "vota" cuánto vale cada unidad de riesgo (β).
#   El lambda promedio es el precio promedio que el mercado pagó por ese riesgo
#   a lo largo de todo el período. Su varianza temporal nos dice qué tan estable
#   fue ese precio semana a semana.
# ============================================================

print("\n" + "="*60)
print("SEGUNDO PASS: Fama-MacBeth (regresión por período)")
print("="*60)

# Preparamos la matriz de betas para el segundo pass
# Cada fila es un activo, cada columna es una beta
# Las X del segundo pass son FIJAS (las mismas betas en cada período t)
X_cs = sm.add_constant(betas_fijas.set_index("ticker")[["beta_mkt", "beta_fx", "beta_tasa"]])

# Lista donde guardaremos los lambdas de CADA período
# Al final esta lista tendrá T filas (una por semana/período)
lambdas_por_periodo = []

# Iteramos sobre cada período t del segundo pass
# Para cada t: Y = exceso de rendimiento de cada activo EN ESE período
# X = betas fijas (las mismas para todos los t)
for fecha, fila_t in base_df.iterrows():

    # Vector de excesos de los N activos en el período t
    # Y_t = [R_NFLX,t - r_f,t, R_GFNORTEO,t - r_f,t, ...]
    excesos_t = {}
    for tk in TICKERS:
        excesos_t[tk] = fila_t[tk] - fila_t["rf_lag"]

    # Convertimos a Series indexada por ticker (orden = mismo que X_cs)
    Y_t = pd.Series(excesos_t).reindex(betas_fijas["ticker"].values)

    # Regresión cross-section en el período t:
    #   Y_t (vector Nx1) = X_cs (NxK) * λ_t (Kx1) + ε_t
    # Solo corremos si no hay NaN en Y_t
    if Y_t.isna().any():
        continue

    try:
        # OLS con los N activos como observaciones y las betas como predictores
        # Este es el corazón del segundo pass de Fama-MacBeth
        modelo_t = sm.OLS(Y_t.values, X_cs.values).fit()

        # Guardamos los lambdas del período t
        # orden: [λ0_t, λ_mkt_t, λ_fx_t, λ_tasa_t]
        lambdas_por_periodo.append({
            "fecha":      fecha,
            "lambda_0":   modelo_t.params[0],   # Intercepto (debería ser ≈ 0)
            "lambda_mkt": modelo_t.params[1],   # Prima de riesgo de mercado en t
            "lambda_fx":  modelo_t.params[2],   # Prima de riesgo cambiaria en t
            "lambda_tasa":modelo_t.params[3]    # Prima de riesgo de tasas en t
        })
    except Exception:
        # Si la regresión falla en algún período (ej. matriz singular), lo saltamos
        continue

# Convertimos la lista de lambdas a DataFrame
# Cada fila es un período, cada columna es un lambda
lambdas_df = pd.DataFrame(lambdas_por_periodo).set_index("fecha")

print(f"\nPeríodos con regresión exitosa: {len(lambdas_df)}")
print("\nPrimeras filas de lambdas por período (segundo pass):")
print(lambdas_df.head().round(6))


# ============================================================
# INFERENCIA FAMA-MacBETH
# ============================================================
# Promediamos los lambdas de todos los períodos y calculamos los errores estándar
# sobre la distribución temporal de los lambdas.
#
# Este es el paso que distingue Fama-MacBeth de OLS cross-section simple:
#
#   λ̄ = (1/T) * Σ_t λ_t
#   SE(λ̄) = std(λ_t) / sqrt(T)       ← error estándar de Fama-MacBeth
#   t-stat = λ̄ / SE(λ̄)
#
# Los errores de OLS subestimarían SE porque asumen que los residuos
# cross-section son independientes entre períodos → no es cierto en finanzas.
# El error de FM captura la incertidumbre de que λ varía semana a semana.
# ============================================================

print("\n" + "="*60)
print("INFERENCIA FAMA-MacBETH: promedios y errores estándar")
print("="*60)

T = len(lambdas_df)   # Número de períodos usados

resultados_fm = {}

for col in ["lambda_0", "lambda_mkt", "lambda_fx", "lambda_tasa"]:

    serie = lambdas_df[col].dropna()
    n     = len(serie)

    media = serie.mean()                    # λ̄ = promedio temporal
    std   = serie.std()                     # Desviación estándar temporal
    se_fm = std / np.sqrt(n)               # Error estándar de Fama-MacBeth
    t_stat = media / se_fm if se_fm > 0 else np.nan
    # p-value de dos colas usando distribución t con T-1 grados de libertad
    p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df=n - 1)) if not np.isnan(t_stat) else np.nan

    resultados_fm[col] = {
        "lambda_promedio": media,
        "std_temporal":    std,
        "se_fm":           se_fm,
        "t_stat":          t_stat,
        "p_value":         p_val,
        "significativo":   "Sí" if abs(t_stat) > 1.96 else "No"
    }

resultados_fm_df = pd.DataFrame(resultados_fm).T.reset_index()
resultados_fm_df.columns = ["Factor", "Lambda_promedio", "Std_temporal", "SE_FM", "t_stat", "p_value", "Significativo_5pct"]

# Etiquetas legibles
resultados_fm_df["Factor"] = ["Intercepto (λ0)", "Prima mercado (λ_mkt)",
                               "Prima FX (λ_fx)", "Prima tasa (λ_tasa)"]

print("\nPrimas de riesgo estimadas por Fama-MacBeth:")
print(resultados_fm_df.round(6).to_string(index=False))

print("\nInterpretación:")
print("  λ0 ≈ 0       → modelo bien especificado (sin mispricing sistemático)")
print("  λ_mkt > 0    → el mercado recompensa el riesgo sistemático")
print("  λ_fx > 0     → el mercado recompensa la exposición cambiaria")
print("  λ_tasa > 0/< 0 → el mercado recompensa/penaliza la exposición a tasas")
print("  |t| > 1.96   → prima significativa al nivel del 5%")


# ============================================================
# RENDIMIENTOS ESPERADOS Y ALPHA BAJO FAMA-MacBETH
# ============================================================
# Con los lambdas promedio calculamos el rendimiento esperado de cada activo:
#   exceso_apt_i = λ0 + λ_mkt*β_mkt,i + λ_fx*β_fx,i + λ_tasa*β_tasa,i
#   E[R_i] = r_f_media + exceso_apt_i
#   alpha_i = R_i_obs - E[R_i]
# ============================================================

print("\n" + "="*60)
print("RENDIMIENTOS ESPERADOS Y ALPHA BAJO FAMA-MacBETH")
print("="*60)

# Extraemos los lambdas promedio
lam = {row["Factor"]: row["Lambda_promedio"] for _, row in resultados_fm_df.iterrows()}

rf_media = base_df["rf_lag"].mean()   # Tasa libre de riesgo promedio del período

resultados_apt = betas_fijas.copy()

# Exceso estimado por el modelo para cada activo
resultados_apt["exceso_fm"] = (
    resultados_fm_df.loc[0, "Lambda_promedio"] +                    # λ0
    resultados_fm_df.loc[1, "Lambda_promedio"] * resultados_apt["beta_mkt"]  +  # λ_mkt * β_mkt
    resultados_fm_df.loc[2, "Lambda_promedio"] * resultados_apt["beta_fx"]   +  # λ_fx  * β_fx
    resultados_fm_df.loc[3, "Lambda_promedio"] * resultados_apt["beta_tasa"]     # λ_tasa* β_tasa
)

# Rendimiento total esperado (semanal)
resultados_apt["rendimiento_fm"] = rf_media + resultados_apt["exceso_fm"]

# Alpha: diferencia entre rendimiento observado y estimado por el modelo
resultados_apt["alpha_fm"] = resultados_apt["rendimiento_obs"] - resultados_apt["rendimiento_fm"]

# Anualización con capitalización compuesta (52 semanas)
resultados_apt["rend_obs_anual"] = (1 + resultados_apt["rendimiento_obs"]) ** 52 - 1
resultados_apt["rend_fm_anual"]  = (1 + resultados_apt["rendimiento_fm"])  ** 52 - 1
resultados_apt["alpha_anual"]    = resultados_apt["rend_obs_anual"] - resultados_apt["rend_fm_anual"]

resultados_apt = resultados_apt.sort_values("alpha_fm", ascending=False).reset_index(drop=True)

print("\nResultados Fama-MacBeth: rendimientos anualizados y alpha:")
cols = ["ticker", "beta_mkt", "beta_fx", "beta_tasa", "rend_obs_anual", "rend_fm_anual", "alpha_anual"]
print(resultados_apt[cols].round(4).to_string(index=False))


# ============================================================
# GRÁFICAS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6))


# --- GRÁFICA 1: Evolución temporal de los lambdas ---
# Muestra cómo varía semana a semana el precio del riesgo para cada factor.
# Esto es exclusivo de Fama-MacBeth: el APT two-pass simple NO produce esta gráfica
# porque solo estima UN lambda (el promedio), no la serie completa.

ax1 = axes[0]
colores_lambda = {"lambda_mkt": "#1f77b4", "lambda_fx": "#ff7f0e", "lambda_tasa": "#2ca02c"}
etiquetas      = {"lambda_mkt": "λ mercado", "lambda_fx": "λ FX", "lambda_tasa": "λ tasa"}

for col, color in colores_lambda.items():
    # Media móvil de 8 semanas para suavizar la serie y ver la tendencia
    # rolling(8).mean() en pandas equivale a rollmean(x, 8) en R
    media_movil = lambdas_df[col].rolling(8).mean()
    ax1.plot(lambdas_df.index, lambdas_df[col],
             alpha=0.2, color=color, linewidth=0.6)          # Serie original (tenue)
    ax1.plot(lambdas_df.index, media_movil,
             color=color, linewidth=1.4, label=etiquetas[col])  # Tendencia suavizada

ax1.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
ax1.set_title("Evolución temporal de los λ\n(media móvil 8 semanas)", fontweight="bold", fontsize=10)
ax1.set_ylabel("Lambda estimado", fontsize=9)
ax1.legend(fontsize=8)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y*100:.2f}%"))
ax1.grid(True, linestyle="--", alpha=0.3)


# --- GRÁFICA 2: Rendimiento observado vs. estimado por FM ---
# Idéntica en concepto a la del script APT, pero ahora con los lambdas de FM

ax2 = axes[1]
colores = ["#2ca25f" if a > 0 else "#e34a33" for a in resultados_apt["alpha_anual"]]

lim_min = min(resultados_apt[["rend_fm_anual", "rend_obs_anual"]].min()) - 0.03
lim_max = max(resultados_apt[["rend_fm_anual", "rend_obs_anual"]].max()) + 0.03

ax2.plot([lim_min, lim_max], [lim_min, lim_max],
         color="grey", linestyle="dashed", linewidth=0.9)

for _, fila in resultados_apt.iterrows():
    ax2.vlines(
        x          = fila["rend_fm_anual"],
        ymin       = min(fila["rend_fm_anual"], fila["rend_obs_anual"]),
        ymax       = max(fila["rend_fm_anual"], fila["rend_obs_anual"]),
        linestyles = "dotted",
        colors     = "#2ca25f" if fila["alpha_anual"] > 0 else "#e34a33",
        linewidth  = 0.7
    )

ax2.scatter(resultados_apt["rend_fm_anual"], resultados_apt["rend_obs_anual"],
            c=colores, s=80, zorder=5)

for _, fila in resultados_apt.iterrows():
    ax2.annotate(fila["ticker"],
                 xy=(fila["rend_fm_anual"], fila["rend_obs_anual"]),
                 xytext=(0, 8), textcoords="offset points",
                 fontsize=7.5, fontweight="bold")

ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x*100:.1f}%"))
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y*100:.1f}%"))
ax2.set_title("Observado vs. estimado\n(Fama-MacBeth)", fontweight="bold", fontsize=10)
ax2.set_xlabel("Rendimiento estimado FM (anual)", fontsize=9)
ax2.set_ylabel("Rendimiento observado (anual)", fontsize=9)
ax2.grid(True, linestyle="--", alpha=0.3)

from matplotlib.patches import Patch
leyenda = [Patch(color="#2ca25f", label="Alpha positivo"),
           Patch(color="#e34a33", label="Alpha negativo")]
ax2.legend(handles=leyenda, loc="lower right", fontsize=8)


# --- GRÁFICA 3: Barras de alpha anual por activo ---

ax3 = axes[2]
apt_ord = resultados_apt.sort_values("alpha_anual")
colores_bar = ["#2ca25f" if a > 0 else "#e34a33" for a in apt_ord["alpha_anual"]]

ax3.barh(apt_ord["ticker"], apt_ord["alpha_anual"], color=colores_bar)
ax3.axvline(x=0, color="black", linewidth=0.8)
ax3.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x*100:.1f}%"))
ax3.set_title("Alpha anual\n(Fama-MacBeth)", fontweight="bold", fontsize=10)
ax3.set_xlabel("Alpha anual", fontsize=9)
ax3.grid(True, linestyle="--", alpha=0.3, axis="x")


plt.suptitle("Fama-MacBeth Two-Pass Regression — APT Multifactorial\n"
             "Factores: mercado, tipo de cambio y cambios en tasa libre de riesgo",
             fontsize=10, color="gray", y=1.02)
plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/fama_macbeth_graficas.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nGráficas guardadas en fama_macbeth_graficas.png")


# ============================================================
# COMPARACIÓN: APT TWO-PASS SIMPLE vs. FAMA-MacBETH
# ============================================================
# Este bloque muestra la diferencia práctica entre los dos enfoques.
# Si los lambdas son similares pero los errores estándar son distintos,
# significa que OLS estaba subestimando la incertidumbre.
#
# APT two-pass "simple" del script anterior:
#   Corre UNA regresión con los promedios → lambdas puntuales sin corrección temporal
#
# Fama-MacBeth (este script):
#   Corre una regresión por período → promedia los lambdas → errores estándar honestos
#   La varianza de los λ_t refleja que el precio del riesgo NO ES CONSTANTE en el tiempo.

print("\n" + "="*60)
print("DIFERENCIAS METODOLÓGICAS: APT simple vs. Fama-MacBeth")
print("="*60)
print("""
  PRIMER PASS:
    Ambos usan la misma regresión de serie de tiempo → betas idénticas.

  SEGUNDO PASS:
    APT simple:    1 regresión × N activos (usa exceso_promedio como Y)
                   → 1 juego de lambdas
                   → Errores estándar de OLS (ignoran correlación temporal)

    Fama-MacBeth:  T regresiones × N activos (una por período)
                   → T juegos de lambdas → se promedian
                   → Errores estándar = std(λ_t)/sqrt(T)
                   → Capturan que el precio del riesgo varía semana a semana

  CUÁNDO IMPORTA LA DIFERENCIA:
    Si los lambdas son estables en el tiempo → ambos darán resultados similares.
    Si los lambdas varían mucho (ej. durante crisis, cambios de política) →
    el error estándar de FM será mayor → p-values más altos → más honesto.

  INTERCEPTO (λ0):
    Teóricamente debería ser 0 si se trabaja con excesos y el modelo es completo.
    Si λ0 ≠ 0 → hay mispricing sistemático que los factores no explican.
    En la práctica casi nunca es exactamente 0 por errores de medición y
    por la limitación de tener pocos activos.
""")

print("\nLambdas promedio estimados por Fama-MacBeth:")
for _, row in resultados_fm_df.iterrows():
    print(f"  {row['Factor']:25s}: λ̄ = {row['Lambda_promedio']:+.6f}  "
          f"SE = {row['SE_FM']:.6f}  t = {row['t_stat']:+.3f}  "
          f"Significativo: {row['Significativo_5pct']}")