"""Análisis de precio, volumen e importe estimado con datos de Yahoo Finance.

El punto de entrada principal es :func:`ANALISIS_IMPORTE`. La función construye
tres ventanas alrededor de una fecha de análisis (pre, actual y post), devuelve
un DataFrame por activo y, opcionalmente, genera:

1. Un gráfico de líneas de volumen, RSI e importe.
2. Un gráfico de velas con volumen, RSI, importe, VWAP y perfil de volumen.

Yahoo Finance no publica el importe oficial negociado. Por eso se conserva una
jerarquía explícita de aproximaciones:

* VWAP intradía de Yahoo (5 minutos), cuando existe y cubre suficientemente el
  volumen diario.
* VWAP aproximado al agregar barras diarias para semanas o meses.
* Precio típico HLC por volumen para barras diarias sin intradía utilizable.

Ejemplo
-------
>>> from ANALISIS_IMPORTE import ANALISIS_IMPORTE
>>> df = ANALISIS_IMPORTE(
...     activo="GMEXICOB.MX",
...     dia_analizar="2026-08-24",
...     ventana_pre=5,
...     ventana_actual=5,
...     ventana_post=5,
...     temporalidad="dia",
... )
"""

from __future__ import annotations

import warnings
from typing import Iterable

import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd
import yfinance as yf


_ALIASES_TEMPORALIDAD = {
    "d": "dia",
    "day": "dia",
    "daily": "dia",
    "dia": "dia",
    "día": "dia",
    "diario": "dia",
    "w": "semana",
    "week": "semana",
    "weekly": "semana",
    "semana": "semana",
    "semanal": "semana",
    "m": "mes",
    "month": "mes",
    "monthly": "mes",
    "mes": "mes",
    "mensual": "mes",
}


def _normalizar_temporalidad(temporalidad: str) -> str:
    clave = str(temporalidad).strip().lower()
    if clave not in _ALIASES_TEMPORALIDAD:
        opciones = "dia, semana o mes"
        raise ValueError(f"temporalidad debe ser una de: {opciones}")
    return _ALIASES_TEMPORALIDAD[clave]


def _validar_ventanas(
    ventana_pre: int,
    ventana_actual: int,
    ventana_post: int,
) -> tuple[int, int, int]:
    valores = {
        "ventana_pre": ventana_pre,
        "ventana_actual": ventana_actual,
        "ventana_post": ventana_post,
    }
    for nombre, valor in valores.items():
        if isinstance(valor, bool) or not isinstance(valor, (int, np.integer)):
            raise TypeError(f"{nombre} debe ser un entero")
        if valor < 0:
            raise ValueError(f"{nombre} no puede ser negativo")
    if ventana_actual == 0:
        raise ValueError("ventana_actual debe contener al menos un periodo")
    return int(ventana_pre), int(ventana_actual), int(ventana_post)


def _fecha_sin_zona(fecha: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(fecha)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _construir_ventanas(
    dia_analizar: str | pd.Timestamp,
    ventana_pre: int,
    ventana_actual: int,
    ventana_post: int,
    temporalidad: str,
) -> dict[str, pd.DatetimeIndex]:
    """Crea las fechas esperadas de PRE, ACTUAL y POST."""
    fecha = _fecha_sin_zona(dia_analizar)

    if temporalidad == "dia":
        inicio_actual = pd.offsets.BDay().rollforward(fecha)
        pre = (
            pd.bdate_range(end=inicio_actual - pd.offsets.BDay(1), periods=ventana_pre)
            if ventana_pre
            else pd.DatetimeIndex([])
        )
        actual = pd.bdate_range(start=inicio_actual, periods=ventana_actual)
        inicio_post = actual[-1] + pd.offsets.BDay(1)
        post = (
            pd.bdate_range(start=inicio_post, periods=ventana_post)
            if ventana_post
            else pd.DatetimeIndex([])
        )
    elif temporalidad == "semana":
        # Periodos de mercado lunes-viernes, etiquetados por el lunes.
        inicio_actual = fecha.to_period("W-SUN").start_time
        pre = pd.DatetimeIndex(
            [inicio_actual - pd.DateOffset(weeks=i) for i in range(ventana_pre, 0, -1)]
        )
        actual = pd.date_range(inicio_actual, periods=ventana_actual, freq="7D")
        post = pd.date_range(
            actual[-1] + pd.DateOffset(weeks=1),
            periods=ventana_post,
            freq="7D",
        )
    else:  # mes
        inicio_actual = fecha.to_period("M").start_time
        pre = pd.DatetimeIndex(
            [inicio_actual - pd.DateOffset(months=i) for i in range(ventana_pre, 0, -1)]
        )
        actual = pd.date_range(inicio_actual, periods=ventana_actual, freq="MS")
        post = pd.date_range(
            actual[-1] + pd.offsets.MonthBegin(1),
            periods=ventana_post,
            freq="MS",
        )

    return {"PRE": pre, "ACTUAL": actual, "POST": post}


def _fin_del_periodo(fecha_inicio: pd.Timestamp, temporalidad: str) -> pd.Timestamp:
    if temporalidad == "dia":
        return fecha_inicio
    if temporalidad == "semana":
        return fecha_inicio + pd.Timedelta(days=4)
    return fecha_inicio + pd.offsets.MonthEnd(0)


def _rango_descarga(
    ventanas: dict[str, pd.DatetimeIndex],
    temporalidad: str,
    calentamiento: int,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    fechas = [fecha for indice in ventanas.values() for fecha in indice]
    primera, ultima = min(fechas), max(fechas)

    if temporalidad == "dia":
        # Holgura adicional para festivos y cierres extraordinarios.
        inicio = primera - pd.Timedelta(days=int(calentamiento * 1.8) + 15)
    elif temporalidad == "semana":
        inicio = primera - pd.DateOffset(weeks=calentamiento + 2)
    else:
        inicio = primera - pd.DateOffset(months=calentamiento + 2)

    # yf.download interpreta end como límite exclusivo.
    fin = _fin_del_periodo(ultima, temporalidad) + pd.Timedelta(days=2)
    return inicio.normalize(), fin.normalize()


def _aplanar_columnas_yahoo(raw: pd.DataFrame, activo: str) -> pd.DataFrame:
    data = raw.copy()
    if isinstance(data.columns, pd.MultiIndex):
        ultimo_nivel = data.columns.get_level_values(-1)
        if activo in ultimo_nivel:
            data = data.xs(activo, axis=1, level=-1)
        else:
            data.columns = data.columns.get_level_values(0)

    columnas = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    presentes = [columna for columna in columnas if columna in data.columns]
    data = data.loc[:, presentes].copy()
    data = data.loc[:, ~data.columns.duplicated()]
    data.columns.name = None
    return data


def _descargar_diario(
    activo: str,
    inicio: pd.Timestamp,
    fin: pd.Timestamp,
) -> pd.DataFrame:
    try:
        raw = yf.download(
            tickers=activo,
            start=inicio.strftime("%Y-%m-%d"),
            end=fin.strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=False,
            actions=False,
            progress=False,
        )
    except Exception as exc:  # yfinance puede fallar por red o símbolo
        warnings.warn(
            f"Yahoo Finance no pudo descargar {activo}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame()

    if raw.empty:
        warnings.warn(
            f"Yahoo Finance no devolvió datos para {activo}.",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame()

    data = _aplanar_columnas_yahoo(raw, activo)
    requeridas = {"Open", "High", "Low", "Close", "Volume"}
    faltantes = requeridas.difference(data.columns)
    if faltantes:
        warnings.warn(
            f"Yahoo no devolvió las columnas requeridas: {sorted(faltantes)}",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame()

    indice = pd.DatetimeIndex(data.index)
    if indice.tz is not None:
        indice = indice.tz_localize(None)
    data.index = indice.normalize()
    data = data[~data.index.duplicated(keep="last")].sort_index()
    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data["Volume"] = pd.to_numeric(data["Volume"], errors="coerce").fillna(0.0)
    return data


def _agregar_periodos(data_diaria: pd.DataFrame, temporalidad: str) -> pd.DataFrame:
    diario = data_diaria.copy()
    diario["Precio_Tipico_Diario"] = (
        diario["High"] + diario["Low"] + diario["Close"]
    ) / 3.0
    diario["TP_x_Volumen_Diario"] = diario["Precio_Tipico_Diario"] * diario["Volume"]

    if temporalidad == "dia":
        claves = diario.index
    elif temporalidad == "semana":
        claves = diario.index.to_period("W-SUN").start_time
    else:
        claves = diario.index.to_period("M").start_time

    diario["Periodo"] = pd.DatetimeIndex(claves)
    agregaciones: dict[str, str] = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
        "TP_x_Volumen_Diario": "sum",
    }
    if "Adj Close" in diario.columns:
        agregaciones["Adj Close"] = "last"

    resultado = diario.groupby("Periodo", sort=True).agg(agregaciones)
    resultado.index = pd.DatetimeIndex(resultado.index, name="Fecha")
    return resultado


def _rsi_wilder(cierre: pd.Series, periodo: int) -> pd.Series:
    cambios = cierre.diff()
    ganancias = cambios.clip(lower=0.0)
    perdidas = -cambios.clip(upper=0.0)
    promedio_ganancias = ganancias.ewm(
        alpha=1.0 / periodo,
        adjust=False,
        min_periods=periodo,
    ).mean()
    promedio_perdidas = perdidas.ewm(
        alpha=1.0 / periodo,
        adjust=False,
        min_periods=periodo,
    ).mean()
    rs = promedio_ganancias / promedio_perdidas.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Una serie sin pérdidas durante todo el periodo equivale a RSI 100.
    rsi = rsi.mask((promedio_perdidas == 0) & (promedio_ganancias > 0), 100.0)
    return rsi.clip(0.0, 100.0)


def _calcular_metricas(
    data: pd.DataFrame,
    temporalidad: str,
    rsi_periodo: int,
    ratio_periodos: int,
) -> pd.DataFrame:
    df = data.copy()
    df["Min"] = df["Low"]
    df["Max"] = df["High"]
    df["Volumen"] = df["Volume"]
    df["Precio_Promedio_OC"] = (df["Open"] + df["Close"]) / 2.0
    df["Precio_Tipico_HLC"] = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["Importe_OC"] = df["Precio_Promedio_OC"] * df["Volume"]
    df["Importe_HLC"] = df["Precio_Tipico_HLC"] * df["Volume"]

    volumen_no_cero = df["Volume"].replace(0.0, np.nan)
    df["VWAP"] = df["TP_x_Volumen_Diario"] / volumen_no_cero
    df["Importe_VWAP"] = df["VWAP"] * df["Volume"]
    df["Importe"] = df["Importe_VWAP"].fillna(df["Importe_HLC"])

    if temporalidad == "dia":
        df["Metodo_Importe"] = "Precio típico HLC × volumen"
    else:
        df["Metodo_Importe"] = "VWAP aproximado con barras diarias Yahoo"

    df["RSI"] = _rsi_wilder(df["Close"], rsi_periodo)
    df["Rendimiento_Pct"] = df["Close"].pct_change() * 100.0
    df["Rango_Pct"] = (df["High"] - df["Low"]) / df["Open"].replace(0.0, np.nan) * 100.0

    media_importe_previa = df["Importe"].shift(1).rolling(
        ratio_periodos,
        min_periods=ratio_periodos,
    ).mean()
    media_volumen_previa = df["Volume"].shift(1).rolling(
        ratio_periodos,
        min_periods=ratio_periodos,
    ).mean()
    df[f"Importe_Promedio_{ratio_periodos}"] = media_importe_previa
    df[f"Ratio_Importe_{ratio_periodos}"] = df["Importe"] / media_importe_previa
    df[f"Volumen_Relativo_{ratio_periodos}"] = df["Volume"] / media_volumen_previa
    df["Importe_Millones"] = df["Importe"] / 1_000_000.0
    return df


def _descargar_vwap_intradia(
    activo: str,
    inicio: pd.Timestamp,
    fin: pd.Timestamp,
    intervalo: str,
) -> pd.DataFrame:
    """Intenta estimar VWAP por sesión con barras intradía de Yahoo."""
    hoy = pd.Timestamp.now().normalize()
    limite_retencion = hoy - pd.Timedelta(days=59)
    inicio_consulta = max(inicio, limite_retencion)
    fin_consulta = min(fin, hoy) + pd.Timedelta(days=1)
    if inicio_consulta >= fin_consulta:
        return pd.DataFrame()

    try:
        raw = yf.download(
            tickers=activo,
            start=inicio_consulta.strftime("%Y-%m-%d"),
            end=fin_consulta.strftime("%Y-%m-%d"),
            interval=intervalo,
            auto_adjust=False,
            actions=False,
            prepost=False,
            progress=False,
        )
    except Exception:
        return pd.DataFrame()

    if raw.empty:
        return pd.DataFrame()
    intra = _aplanar_columnas_yahoo(raw, activo)
    requeridas = {"High", "Low", "Close", "Volume"}
    if not requeridas.issubset(intra.columns):
        return pd.DataFrame()

    indice = pd.DatetimeIndex(intra.index)
    if indice.tz is not None:
        # Se elimina la zona sin convertirla para conservar el día local de bolsa.
        indice = indice.tz_localize(None)
    intra.index = indice
    intra["Volume"] = pd.to_numeric(intra["Volume"], errors="coerce").fillna(0.0)
    intra["Precio_Tipico"] = (intra["High"] + intra["Low"] + intra["Close"]) / 3.0
    intra["TP_x_Volumen"] = intra["Precio_Tipico"] * intra["Volume"]
    intra["Fecha"] = intra.index.normalize()

    agregado = intra.groupby("Fecha").agg(
        Volumen_Intradia=("Volume", "sum"),
        Numerador_VWAP_Intradia=("TP_x_Volumen", "sum"),
    )
    agregado["VWAP_Intradia"] = (
        agregado["Numerador_VWAP_Intradia"]
        / agregado["Volumen_Intradia"].replace(0.0, np.nan)
    )
    return agregado


def _incorporar_vwap_intradia(
    df: pd.DataFrame,
    activo: str,
    inicio: pd.Timestamp,
    fin: pd.Timestamp,
    intervalo: str,
    cobertura_minima: float,
) -> pd.DataFrame:
    intra = _descargar_vwap_intradia(activo, inicio, fin, intervalo)
    if intra.empty:
        return df

    resultado = df.copy()
    alineado = intra.reindex(resultado.index)
    cobertura = alineado["Volumen_Intradia"] / resultado["Volume"].replace(0.0, np.nan)
    utilizable = (
        alineado["VWAP_Intradia"].notna()
        & cobertura.between(cobertura_minima, 1.20, inclusive="both")
    )
    resultado["Cobertura_Volumen_Intradia"] = cobertura
    resultado.loc[utilizable, "VWAP"] = alineado.loc[utilizable, "VWAP_Intradia"]
    resultado.loc[utilizable, "Importe_VWAP"] = (
        resultado.loc[utilizable, "VWAP"] * resultado.loc[utilizable, "Volume"]
    )
    resultado.loc[utilizable, "Importe"] = resultado.loc[utilizable, "Importe_VWAP"]
    resultado.loc[utilizable, "Metodo_Importe"] = f"VWAP intradía Yahoo ({intervalo})"
    return resultado


def _etiquetar_ventanas(
    df: pd.DataFrame,
    ventanas: dict[str, pd.DatetimeIndex],
    ultimo_dia_yahoo: pd.Timestamp,
    temporalidad: str,
) -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    esperado_a_ventana = {
        fecha: nombre
        for nombre, fechas in ventanas.items()
        for fecha in fechas
    }
    fechas_esperadas = pd.DatetimeIndex(sorted(esperado_a_ventana))
    resultado = df.loc[df.index.intersection(fechas_esperadas)].copy()
    resultado.index.name = "Fecha"
    resultado["Ventana"] = [esperado_a_ventana[fecha] for fecha in resultado.index]
    resultado["Periodo_Completo"] = [
        _fin_del_periodo(fecha, temporalidad) <= ultimo_dia_yahoo
        for fecha in resultado.index
    ]

    avisos: list[str] = []
    faltantes_por_ventana: dict[str, list[str]] = {}
    for nombre, fechas in ventanas.items():
        faltantes = [fecha for fecha in fechas if fecha not in resultado.index]
        incompletos = [
            fecha
            for fecha in fechas
            if fecha in resultado.index
            and not bool(resultado.loc[fecha, "Periodo_Completo"])
        ]
        faltantes_por_ventana[nombre] = [fecha.strftime("%Y-%m-%d") for fecha in faltantes]
        if faltantes:
            avisos.append(
                f"Faltan {len(faltantes)} de {len(fechas)} periodos en la ventana "
                f"{nombre}: Yahoo no devolvió barra (festivo, suspensión o fecha futura)."
            )
        if incompletos:
            avisos.append(
                f"La ventana {nombre} contiene {len(incompletos)} periodo(s) todavía "
                "incompleto(s); sus cifras pueden cambiar."
            )

    return resultado, avisos, faltantes_por_ventana


def _ordenar_columnas(df: pd.DataFrame, ratio_periodos: int) -> pd.DataFrame:
    principales = [
        "Ventana",
        "Periodo_Completo",
        "Min",
        "Max",
        "Open",
        "Close",
        "Volumen",
        "Precio_Promedio_OC",
        "Precio_Tipico_HLC",
        "VWAP",
        "Importe_OC",
        "Importe_HLC",
        "Importe_VWAP",
        "Importe",
        "Importe_Millones",
        "Metodo_Importe",
        "RSI",
        "Rendimiento_Pct",
        "Rango_Pct",
        f"Importe_Promedio_{ratio_periodos}",
        f"Ratio_Importe_{ratio_periodos}",
        f"Volumen_Relativo_{ratio_periodos}",
        "Cobertura_Volumen_Intradia",
        "Low",
        "High",
        "Volume",
        "Adj Close",
    ]
    presentes = [columna for columna in principales if columna in df.columns]
    restantes = [columna for columna in df.columns if columna not in presentes]
    return df.loc[:, presentes + restantes]


def crear_dataframe_importe(
    activo: str,
    dia_analizar: str | pd.Timestamp,
    ventana_pre: int = 5,
    ventana_actual: int = 5,
    ventana_post: int = 5,
    temporalidad: str = "dia",
    rsi_periodo: int = 14,
    ratio_periodos: int = 20,
    intentar_vwap_intradia: bool = True,
    intervalo_intradia: str = "5m",
    cobertura_intradia_minima: float = 0.85,
) -> pd.DataFrame:
    """Descarga Yahoo Finance y devuelve el DataFrame de análisis por activo.

    Las ventanas se interpretan en la temporalidad seleccionada. En diario se
    usan lunes a viernes; Yahoo determina si realmente existió negociación. En
    semanal y mensual las barras diarias se agregan localmente.

    El índice se llama ``Fecha`` y sólo contiene periodos con datos disponibles.
    Los faltantes quedan tanto en avisos de Python como en ``df.attrs``.
    """
    if not isinstance(activo, str) or not activo.strip():
        raise ValueError("activo debe ser una clave válida de Yahoo Finance")
    activo = activo.strip()
    temporalidad_normalizada = _normalizar_temporalidad(temporalidad)
    ventana_pre, ventana_actual, ventana_post = _validar_ventanas(
        ventana_pre,
        ventana_actual,
        ventana_post,
    )
    if rsi_periodo < 2:
        raise ValueError("rsi_periodo debe ser al menos 2")
    if ratio_periodos < 2:
        raise ValueError("ratio_periodos debe ser al menos 2")
    if not 0.0 < cobertura_intradia_minima <= 1.0:
        raise ValueError("cobertura_intradia_minima debe estar entre 0 y 1")

    ventanas = _construir_ventanas(
        dia_analizar,
        ventana_pre,
        ventana_actual,
        ventana_post,
        temporalidad_normalizada,
    )
    calentamiento = max(rsi_periodo, ratio_periodos) + 10
    inicio_descarga, fin_descarga = _rango_descarga(
        ventanas,
        temporalidad_normalizada,
        calentamiento,
    )
    diario = _descargar_diario(activo, inicio_descarga, fin_descarga)

    if diario.empty:
        vacio = pd.DataFrame()
        vacio.index.name = "Fecha"
        vacio.attrs.update(
            activo=activo,
            dia_analizar=str(_fecha_sin_zona(dia_analizar).date()),
            temporalidad=temporalidad_normalizada,
            avisos=[f"No hay datos disponibles para {activo}."],
        )
        return vacio

    ultimo_dia_yahoo = pd.Timestamp(diario.index.max()).normalize()
    periodico = _agregar_periodos(diario, temporalidad_normalizada)
    calculado = _calcular_metricas(
        periodico,
        temporalidad_normalizada,
        rsi_periodo,
        ratio_periodos,
    )

    fechas_esperadas = [fecha for fechas in ventanas.values() for fecha in fechas]
    inicio_ventanas = min(fechas_esperadas)
    fin_ventanas = _fin_del_periodo(max(fechas_esperadas), temporalidad_normalizada)
    if intentar_vwap_intradia and temporalidad_normalizada == "dia":
        calculado = _incorporar_vwap_intradia(
            calculado,
            activo,
            inicio_ventanas,
            fin_ventanas,
            intervalo_intradia,
            cobertura_intradia_minima,
        )
        # El ratio debe reflejar el importe final si alguna sesión mejoró a VWAP.
        promedio = calculado["Importe"].shift(1).rolling(
            ratio_periodos,
            min_periods=ratio_periodos,
        ).mean()
        calculado[f"Importe_Promedio_{ratio_periodos}"] = promedio
        calculado[f"Ratio_Importe_{ratio_periodos}"] = calculado["Importe"] / promedio
        calculado["Importe_Millones"] = calculado["Importe"] / 1_000_000.0

    resultado, avisos, faltantes = _etiquetar_ventanas(
        calculado,
        ventanas,
        ultimo_dia_yahoo,
        temporalidad_normalizada,
    )
    resultado = _ordenar_columnas(resultado, ratio_periodos)
    resultado.attrs.update(
        activo=activo,
        dia_analizar=str(_fecha_sin_zona(dia_analizar).date()),
        temporalidad=temporalidad_normalizada,
        ventanas_esperadas={
            nombre: [fecha.strftime("%Y-%m-%d") for fecha in fechas]
            for nombre, fechas in ventanas.items()
        },
        faltantes=faltantes,
        avisos=avisos,
        ultimo_dia_yahoo=str(ultimo_dia_yahoo.date()),
    )
    for aviso in avisos:
        warnings.warn(f"[ANALISIS_IMPORTE] {aviso}", RuntimeWarning, stacklevel=2)
    return resultado


def normalizar_base_100(serie: pd.Series, base: float = 100.0) -> pd.Series:
    """Normaliza una serie tomando su primer valor válido y no nulo como base."""
    numerica = pd.to_numeric(serie, errors="coerce")
    validos = numerica[numerica.notna() & (numerica != 0)]
    if validos.empty:
        return pd.Series(np.nan, index=serie.index, name=serie.name)
    return numerica / float(validos.iloc[0]) * float(base)


def _sombrear_ventanas_fechas(ejes: Iterable[plt.Axes], df: pd.DataFrame) -> None:
    colores = {"PRE": "#90caf9", "ACTUAL": "#ffe082", "POST": "#a5d6a7"}
    for eje in ejes:
        for nombre, color in colores.items():
            fechas = df.index[df["Ventana"] == nombre]
            if len(fechas):
                eje.axvspan(fechas.min(), fechas.max(), color=color, alpha=0.12)


def graficar_comportamiento(
    df: pd.DataFrame,
    normalizado_base_100: bool = False,
    base: float = 100.0,
    mostrar: bool = True,
) -> plt.Figure | None:
    """Grafica volumen, RSI e importe con escalas separadas o base 100."""
    if df.empty:
        warnings.warn("No hay filas para graficar.", RuntimeWarning, stacklevel=2)
        return None

    activo = df.attrs.get("activo", "Activo")
    series = {
        "Volumen": df["Volumen"],
        "RSI (0-100)": df["RSI"],
        "Importe estimado": df["Importe"],
    }

    if normalizado_base_100:
        fig, eje = plt.subplots(figsize=(14, 6))
        for nombre, serie in series.items():
            eje.plot(df.index, normalizar_base_100(serie, base), marker="o", label=nombre)
        eje.axhline(base, color="gray", linestyle="--", linewidth=1)
        eje.set_ylabel(f"Índice base {base:g}")
        eje.set_title(f"{activo}: volumen, RSI e importe normalizados")
        eje.legend(loc="best")
        eje.grid(alpha=0.25)
        _sombrear_ventanas_fechas([eje], df)
    else:
        fig, ejes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
        configuracion = [
            ("Volumen", "#546e7a", "Títulos / contratos"),
            ("RSI (0-100)", "#7b1fa2", "RSI"),
            ("Importe estimado", "#00897b", "Moneda del activo"),
        ]
        for eje, (nombre, color, etiqueta_y) in zip(ejes, configuracion):
            eje.plot(df.index, series[nombre], color=color, marker="o", linewidth=1.8)
            eje.set_ylabel(etiqueta_y)
            eje.set_title(nombre, loc="left", fontsize=10)
            eje.grid(alpha=0.25)
        ejes[1].axhline(70, color="red", linestyle="--", alpha=0.5)
        ejes[1].axhline(30, color="green", linestyle="--", alpha=0.5)
        ejes[1].set_ylim(0, 100)
        ejes[-1].set_xlabel("Fecha")
        fig.suptitle(f"{activo}: comportamiento de volumen, RSI e importe", fontsize=14)
        _sombrear_ventanas_fechas(ejes, df)

    fig.tight_layout()
    if mostrar:
        plt.show()
    return fig


def _sombrear_ventanas_mpf(axlist: list[plt.Axes], df: pd.DataFrame) -> None:
    colores = {"PRE": "#90caf9", "ACTUAL": "#ffe082", "POST": "#a5d6a7"}
    posiciones = pd.Series(np.arange(len(df)), index=df.index)
    for nombre, color in colores.items():
        indices = df.index[df["Ventana"] == nombre]
        if len(indices):
            izquierda = posiciones.loc[indices].min() - 0.5
            derecha = posiciones.loc[indices].max() + 0.5
            for eje in axlist:
                eje.axvspan(izquierda, derecha, color=color, alpha=0.08, zorder=0)


def graficar_velas_perfil(
    df: pd.DataFrame,
    vol_profile_bins: int = 30,
    mostrar: bool = True,
) -> plt.Figure | None:
    """Grafica velas, volumen, RSI, importe, VWAP y perfil de volumen."""
    if df.empty:
        warnings.warn("No hay filas para graficar.", RuntimeWarning, stacklevel=2)
        return None
    if vol_profile_bins < 5:
        raise ValueError("vol_profile_bins debe ser al menos 5")

    datos = df.loc[:, ["Open", "High", "Low", "Close", "Volume"]].copy()
    datos.index = pd.DatetimeIndex(datos.index)
    plots = [
        mpf.make_addplot(df["VWAP"], panel=0, color="#1565c0", width=1.5, label="VWAP"),
        mpf.make_addplot(df["RSI"], panel=2, color="#7b1fa2", width=1.4, ylabel="RSI"),
        mpf.make_addplot(
            df["Importe"],
            panel=3,
            color="#00897b",
            width=1.4,
            ylabel="Importe",
        ),
    ]
    colores = mpf.make_marketcolors(
        up="#2e7d32",
        down="#c62828",
        edge="inherit",
        wick="inherit",
        volume="#78909c",
    )
    estilo = mpf.make_mpf_style(
        marketcolors=colores,
        gridstyle="--",
        y_on_right=False,
    )
    activo = df.attrs.get("activo", "Activo")
    fig, axlist = mpf.plot(
        datos,
        type="candle",
        style=estilo,
        addplot=plots,
        volume=True,
        panel_ratios=(5, 2, 2, 2),
        title=f"\n{activo}: velas, VWAP, volumen, RSI, importe y perfil de volumen",
        ylabel="Precio",
        ylabel_lower="Volumen",
        figsize=(15, 11),
        returnfig=True,
    )
    ax_precio = axlist[0]

    minimo = float(datos["Low"].min())
    maximo = float(datos["High"].max())
    if np.isfinite(minimo) and np.isfinite(maximo) and maximo > minimo:
        limites = np.linspace(minimo, maximo, vol_profile_bins + 1)
        centros = (limites[:-1] + limites[1:]) / 2.0
        precio_perfil = (datos["High"] + datos["Low"] + datos["Close"]) / 3.0
        perfil, _ = np.histogram(precio_perfil, bins=limites, weights=datos["Volume"])
        if perfil.max() > 0:
            ancho_maximo = max(len(datos) * 0.25, 1.0)
            anchos = perfil / perfil.max() * ancho_maximo
            borde_derecho = len(datos) - 1
            alto = (limites[1] - limites[0]) * 0.85
            ax_precio.barh(
                centros,
                width=-anchos,
                left=borde_derecho,
                height=alto,
                color="gray",
                alpha=0.22,
                zorder=1,
            )
            poc = centros[int(np.argmax(perfil))]
            ax_precio.axhline(poc, color="#f57c00", linestyle=":", linewidth=1.2, label=f"POC {poc:.2f}")

    # RSI 70/30. Cada panel de mplfinance tiene eje principal y secundario.
    if len(axlist) >= 5:
        axlist[4].axhline(70, color="red", linestyle="--", alpha=0.5)
        axlist[4].axhline(30, color="green", linestyle="--", alpha=0.5)
        axlist[4].set_ylim(0, 100)
    _sombrear_ventanas_mpf(axlist[::2], df)
    ax_precio.legend(loc="upper left")

    if mostrar:
        mpf.show()
    return fig


def ANALISIS_IMPORTE(
    activo: str,
    dia_analizar: str | pd.Timestamp,
    ventana_pre: int = 5,
    ventana_actual: int = 5,
    ventana_post: int = 5,
    temporalidad: str = "dia",
    rsi_periodo: int = 14,
    ratio_periodos: int = 20,
    intentar_vwap_intradia: bool = True,
    intervalo_intradia: str = "5m",
    cobertura_intradia_minima: float = 0.85,
    graficar: bool = True,
    normalizado_base_100: bool = False,
    vol_profile_bins: int = 30,
    mostrar: bool = True,
) -> pd.DataFrame:
    """Ejecuta el análisis completo y devuelve el DataFrame del activo.

    ``normalizado_base_100`` afecta al primer gráfico. El segundo siempre conserva
    las escalas naturales de precio, volumen, RSI e importe.
    """
    df = crear_dataframe_importe(
        activo=activo,
        dia_analizar=dia_analizar,
        ventana_pre=ventana_pre,
        ventana_actual=ventana_actual,
        ventana_post=ventana_post,
        temporalidad=temporalidad,
        rsi_periodo=rsi_periodo,
        ratio_periodos=ratio_periodos,
        intentar_vwap_intradia=intentar_vwap_intradia,
        intervalo_intradia=intervalo_intradia,
        cobertura_intradia_minima=cobertura_intradia_minima,
    )
    if graficar and not df.empty:
        graficar_comportamiento(
            df,
            normalizado_base_100=normalizado_base_100,
            mostrar=mostrar,
        )
        graficar_velas_perfil(
            df,
            vol_profile_bins=vol_profile_bins,
            mostrar=mostrar,
        )
    return df


# Alias en minúsculas para quien prefiera la convención habitual de Python.
analisis_importe = ANALISIS_IMPORTE


__all__ = [
    "ANALISIS_IMPORTE",
    "analisis_importe",
    "crear_dataframe_importe",
    "graficar_comportamiento",
    "graficar_velas_perfil",
    "normalizar_base_100",
]
