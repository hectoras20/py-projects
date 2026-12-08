"""
gemini_integration_forIA.py
============================
Capa de integración entre tus funciones de macro_analysis.automated_tools
y Gemini, SIN modificar tus funciones originales.

Instala/actualiza el SDK si hace falta:
    pip install -U google-genai

Requiere tu API key nueva (revoca la anterior que quedó expuesta):
    export GEMINI_API_KEY="tu_key_nueva"
"""

import os
import io
import json
import datetime
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types

import macro_analysis.automated_tools as at  # tus funciones originales, intactas

client = genai.Client(api_key="")
MODEL = "gemini-flash-latest"  # alias siempre vigente; usa "gemini-3.5-flash" si quieres fijar versión


# =========================================================================
# 1) LISTA DINÁMICA: reemplaza tu ACTIVOS_MUESTRA fija
#    Esto NO usa el LLM para inventar fechas de earnings -> usa yfinance,
#    que es el dato real. El LLM solo entra después, para narrar resultados.
# =========================================================================

def _earnings_desde_calendar(tk):
    """Intenta el endpoint .calendar (distinto al de get_earnings_dates,
    a veces responde cuando el otro está caído)."""
    try:
        cal = tk.calendar
    except Exception:
        return []
    if not cal:
        return []
    fechas = []
    if isinstance(cal, dict):
        raw = cal.get("Earnings Date", [])
        if isinstance(raw, (list, tuple)):
            fechas = list(raw)
        elif raw:
            fechas = [raw]
    else:
        try:
            fechas = list(cal.loc["Earnings Date"].dropna().values)
        except Exception:
            fechas = []
    return [pd.Timestamp(f) for f in fechas if f is not None]


def _earnings_desde_get_earnings_dates(tk, limit=8):
    """Endpoint clásico — actualmente inestable/roto para muchos tickers
    (issue reportado incluso en NVDA/AMD, no es problema de tu código:
    https://github.com/ranaroussi/yfinance/issues/2200)."""
    try:
        fechas = tk.get_earnings_dates(limit=limit)
    except Exception:
        return []
    if fechas is None or fechas.empty:
        return []
    return list(fechas.index)


def activos_con_earnings_proximos_forIA(
    universo: list[str],
    dias_adelante: int = 7,
    tz: str = "America/Mexico_City",
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Filtra, de un universo de tickers, cuáles tienen fecha de reporte de
    resultados (earnings) entre hoy (CDMX) y `dias_adelante` días.

    IMPORTANTE (limitación real de los datos, no de este código):
    - get_earnings_dates() de yfinance está actualmente fallando de forma
      generalizada en Yahoo, incluso para tickers grandes como NVDA/AMD.
    - Yahoo prácticamente NO tiene calendario de earnings para tickers .MX
      (BMV) aunque el endpoint funcione perfecto. Para .MX necesitas otra
      fuente (ver nota al final del archivo).
    Por eso esta función prueba DOS endpoints distintos de yfinance antes
    de rendirse con un ticker.

    Args:
        universo: lista de tickers a revisar.
        dias_adelante: ventana de días hacia adelante a considerar.
        tz: zona horaria para "hoy".
        verbose: si True, imprime por qué fuente respondió cada ticker
            (o si ninguna respondió) para que puedas diagnosticar.

    Returns:
        DataFrame con columnas: Ticker, Fecha_Earnings, Dias_Restantes, Fuente
    """
    hoy = pd.Timestamp.now(tz=tz).normalize()
    limite = hoy + pd.Timedelta(days=dias_adelante)
    filas = []
    sin_datos = []

    for ticker in universo:
        tk = yf.Ticker(ticker)

        fechas = _earnings_desde_calendar(tk)
        fuente = "calendar"
        if not fechas:
            fechas = _earnings_desde_get_earnings_dates(tk)
            fuente = "get_earnings_dates"

        if not fechas:
            sin_datos.append(ticker)
            continue

        for f in fechas:
            f_ts = pd.Timestamp(f)
            f_ts = f_ts.tz_convert(tz) if f_ts.tz is not None else f_ts.tz_localize(tz)
            if hoy <= f_ts.normalize() <= limite:
                filas.append({
                    "Ticker": ticker,
                    "Fecha_Earnings": f_ts.date(),
                    "Dias_Restantes": (f_ts.normalize() - hoy).days,
                    "Fuente": fuente,
                })

    if verbose and sin_datos:
        mx = [t for t in sin_datos if t.endswith(".MX")]
        otros = [t for t in sin_datos if not t.endswith(".MX")]
        print(f"\n[i] Sin datos de earnings en yfinance: {len(sin_datos)}/{len(universo)} tickers.")
        if mx:
            print(f"    {len(mx)} son .MX — Yahoo casi nunca tiene este dato para BMV, "
                  f"es esperado (no es un bug de tu código).")
        if otros:
            print(f"    {len(otros)} son de EU/otros mercados: {otros[:10]}"
                  f"{' ...' if len(otros) > 10 else ''}")
            print("    Si son tickers grandes (ej. mega-caps) y aun así fallan, "
                  "es el endpoint de Yahoo caído, no tu universo.")

    return pd.DataFrame(filas).sort_values("Dias_Restantes").reset_index(drop=True)


# =========================================================================
# 2) VISIÓN: mandar tus gráficos (matplotlib) a Gemini para que los describa
#    Tus funciones de plot ya existen — solo capturamos la figura activa.
# =========================================================================

def analizar_grafico_con_gemini_forIA(fig, pregunta: str) -> str:
    """
    Convierte una figura de matplotlib en PNG y se la manda a Gemini junto
    con una pregunta puntual para que la analice.

    Uso:
        import matplotlib.pyplot as plt
        at.plot_advanced_market_profile(ticker="TAL", from_date="2025-01-01")
        fig = plt.gcf()
        print(analizar_grafico_con_gemini_forIA(
            fig, "¿Ves señal de soporte y tendencia alcista clara?"))
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    buf.seek(0)

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=buf.read(), mime_type="image/png"),
            pregunta,
        ],
    )
    return response.text


# =========================================================================
# 3) FUNCTION CALLING: Gemini decide cuándo llamar tus funciones
#    El SDK lee el docstring + type hints para generar el schema solo.
#    IMPORTANTE: estas funciones deben devolver texto/dict, no figuras.
# =========================================================================

def obtener_oportunidades_forIA(universo_csv: str, dias_atras: int = 3) -> str:
    """Ejecuta el escaneo de oportunidades (scan_market_for_bombs) sobre
    una lista de tickers separados por coma y devuelve el resultado como
    texto tabular resumido.

    Args:
        universo_csv: tickers separados por coma, ej "TAL,NCLH,SOFI"
        dias_atras: ventana de días hacia atrás para el escaneo.
    """
    universo = [t.strip() for t in universo_csv.split(",")]
    df = at.scan_market_for_bombs(universo, dias_atras=dias_atras, vol_profile_bins=50)
    return df.to_string(index=False)


def obtener_indicadores_forIA(ticker: str, from_date: str) -> str:
    """Descarga datos de Yahoo Finance y calcula indicadores avanzados
    (SMA, EMA, Bollinger, Estocástico, MACD) para un ticker.

    Args:
        ticker: símbolo del activo, ej "AC.MX"
        from_date: fecha de inicio "YYYY-MM-DD"
    """
    datos = yf.download(ticker, start=from_date, auto_adjust=False, progress=False)
    if isinstance(datos.columns, pd.MultiIndex):
        datos.columns = datos.columns.droplevel(1)
    df_proc = at.calcular_indicadores_avanzados(datos)
    return df_proc.tail(10).to_string()


def chat_con_herramientas_forIA(mensaje_usuario: str) -> str:
    """
    Chat de una sola vuelta donde Gemini puede decidir llamar
    obtener_oportunidades_forIA y/o obtener_indicadores_forIA por sí solo
    (function calling automático del SDK).
    """
    response = client.models.generate_content(
        model=MODEL,
        contents=mensaje_usuario,
        config=types.GenerateContentConfig(
            tools=[obtener_oportunidades_forIA, obtener_indicadores_forIA],
        ),
    )
    return response.text


# =========================================================================
# 4) PROMPT DE SÍNTESIS: para la etapa final, cuando ya tienes
#    df_oportunidades + el texto de plot_advanced_market_profile_visual_performance
#    Aquí SÍ le pasas datos ya calculados por tu código (no que los invente).
# =========================================================================

PROMPT_SINTESIS_FORIA = """
Eres un analista técnico que apoya (no sustituye) la decisión de un trader.
Hoy es {fecha_hoy} (CDMX).

Te doy dos insumos, generados por herramientas cuantitativas (no los inventes,
tómalos como verdad de datos):

1) TABLA DE OPORTUNIDADES (scan_market_for_bombs):
{tabla_oportunidades}

2) LECTURA DE VOLUMEN OPERACIONAL (plot_advanced_market_profile_visual_performance):
{texto_volumen}

3) TICKERS CON EARNINGS EN LOS PRÓXIMOS {dias_adelante} DÍAS (dato real de yfinance):
{tabla_earnings}

Instrucciones:
- Para cada ticker que aparezca en más de una de las tres fuentes, señala el
  cruce explícitamente (ej: "aparece en oportunidades Y tiene earnings esta semana").
- Si el volumen alto corresponde a una "Caída con Presión / Pánico", NO lo
  presentes como señal alcista aunque el score sea alto — adviértelo como
  posible señal falsa.
- Si el perfil de volumen indica zona de mayor trading (POC) por encima del
  precio actual, y el precio muestra tendencia alcista, señala la posible
  contradicción entre "soporte por volumen" y "tendencia alcista" en vez de
  ocultarla.
- No excluyas ningún ticker de la lista; solo anota las observaciones.
- Cierra con una tabla priorizada por Bomba_Score, agregando una columna
  "Earnings_Proximos" (Sí/No) y una columna "Observación".
- No des una recomendación de compra/venta; describe lo que los datos muestran.
"""

def construir_prompt_sintesis_forIA(
    df_oportunidades: pd.DataFrame,
    texto_volumen: str,
    df_earnings: pd.DataFrame,
    dias_adelante: int = 7,
) -> str:
    """Arma el prompt final listo para mandar a Gemini (o para revisar
    a mano antes de mandarlo)."""
    return PROMPT_SINTESIS_FORIA.format(
        fecha_hoy=datetime.date.today().isoformat(),
        tabla_oportunidades=df_oportunidades.to_string(index=False),
        texto_volumen=texto_volumen,
        tabla_earnings=df_earnings.to_string(index=False) if not df_earnings.empty else "Ninguno detectado en la ventana.",
        dias_adelante=dias_adelante,
    )


# =========================================================================
# 5) SCOUTING DIARIO: Gemini + Google Search (grounding) -> lista de tickers
#    Esto SÍ usa búsqueda real, no memoria del modelo. Tú corres esto cada
#    mañana, revisas la lista, y la pasas manualmente al resto del flujo
#    (scan_market_for_bombs, scan_bomb_edri_confluence, etc.)
# =========================================================================

PROMPT_SCOUTING_FORIA = """
Eres un investigador de mercados. Tu única tarea es construir una lista corta
de TICKERS candidatos para un análisis técnico posterior — NO es una
recomendación de inversión ni un análisis final.

Fecha de hoy (CDMX): {fecha_hoy}

Usa la búsqueda para identificar hasta {n_max} tickers que cumplan AL MENOS
UNO de estos criterios, verificado con fuentes reales (calendarios de
earnings, noticias financieras recientes, Investing.com, Yahoo Finance,
BMV, foros como StockTwits/Reddit r/stocks solo como termómetro de
sentimiento):

1. Reportan resultados trimestrales (earnings) entre hoy y los próximos
   {dias_adelante} días.
2. Aparecen mencionados en los últimos 3-5 días por movimiento inusual de
   precio/volumen, catalizador de negocio, upgrade/downgrade de analistas.
3. Fuentes recientes los describen en tendencia alcista y cerca de un
   soporte técnico (menciónalo solo si lo encontraste explícitamente,
   no lo asumas ni lo infieras tú).

Mercados a considerar: {mercados}. Para tickers de la BMV usa el sufijo
".MX" tal como aparece en Yahoo Finance (ej. "GFNORTEO.MX").

REGLA MÁS IMPORTANTE: si no puedes verificar un ticker con la búsqueda,
NO lo incluyas. Prefiero una lista corta y confiable que una larga con
datos inventados.

Formato de salida — RESPONDE ÚNICAMENTE con un arreglo JSON, sin texto
adicional, sin markdown, así:
[{{"ticker": "GFNORTEO.MX", "motivo": "Reporta resultados el 2026-08-05", "fuente": "nombre o dominio de la fuente"}}, ...]
"""


def generar_lista_activos_potenciales_forIA(
    fecha_hoy: str | None = None,
    dias_adelante: int = 7,
    mercados: str = "BMV (México) y NYSE/NASDAQ (EE.UU.)",
    n_max: int = 40,
    tz: str = "America/Mexico_City",
) -> list[dict]:
    """
    Usa Gemini CON búsqueda real (Google Search grounding) para investigar
    y devolver una lista corta de tickers candidatos + motivo + fuente.

    A diferencia de pedirle a Gemini que "sepa" earnings de memoria (lo
    cual alucina), aquí el modelo tiene la herramienta de búsqueda activa
    y se le exige no incluir nada que no haya podido verificar.

    Uso típico (manual, una vez al día):
        candidatos = generar_lista_activos_potenciales_forIA()
        for c in candidatos:
            print(c["ticker"], "-", c["motivo"], f"[{c['fuente']}]")

        # Revisas tú la lista, decides cuáles te convencen, y armas tu
        # universo para el resto del pipeline:
        ACTIVOS_DEL_DIA = [c["ticker"] for c in candidatos]
        df_oportunidades = at.scan_market_for_bombs(ACTIVOS_DEL_DIA, dias_atras=3)

    Returns:
        Lista de dicts: [{"ticker": ..., "motivo": ..., "fuente": ...}, ...]
        (lista vacía si no se pudo parsear o no hubo resultados verificables)
    """
    if fecha_hoy is None:
        fecha_hoy = pd.Timestamp.now(tz=tz).strftime("%Y-%m-%d")

    prompt = PROMPT_SCOUTING_FORIA.format(
        fecha_hoy=fecha_hoy,
        dias_adelante=dias_adelante,
        mercados=mercados,
        n_max=n_max,
    )

    tools = [types.Tool(google_search=types.GoogleSearch())]

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(tools=tools, temperature=0.2),
    )

    texto = response.text.strip()
    # Limpieza por si el modelo agrega fences de markdown pese a la instrucción
    texto = texto.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        candidatos = json.loads(texto)
    except json.JSONDecodeError:
        print("[!] No se pudo parsear la respuesta como JSON. Respuesta cruda:\n", texto)
        return []

    print(f"✅ {len(candidatos)} ticker(s) candidato(s) para {fecha_hoy}:")
    for c in candidatos:
        print(f"   {c.get('ticker'):<15} — {c.get('motivo','')} [{c.get('fuente','')}]")

    return candidatos


# =========================================================================
# EJEMPLO DE USO COMPLETO (flujo diario)
# =========================================================================
if __name__ == "__main__":

    # 1. Cada mañana, corres SOLO esto (investigación real vía Google Search):
    candidatos = generar_lista_activos_potenciales_forIA()

    # 2. Tú revisas la lista (puedes editarla a mano, quitar/agregar tickers)
    ACTIVOS_DEL_DIA = [c["ticker"] for c in candidatos]

    # (opcional) agrega/quita tickers a mano antes de correr el resto:
    # ACTIVOS_DEL_DIA += ["TAL", "DINEB.MX"]
    # ACTIVOS_DEL_DIA.remove("ALGUN_TICKER_QUE_NO_TE_CONVENCE")

    # 3. Corres tu flujo de siempre, sin tocar nada de lo que ya tienes:
    df_oportunidades = at.scan_market_for_bombs(ACTIVOS_DEL_DIA, dias_atras=3, vol_profile_bins=50)
    print("\n=== TABLA DE OPORTUNIDADES NOMINADAS ===")
    print(df_oportunidades)

    # 4. (opcional) earnings reales de yfinance sobre esa misma lista corta,
    #    como segunda verificación (más rápido ahora porque la lista es chica):
    df_earnings = activos_con_earnings_proximos_forIA(ACTIVOS_DEL_DIA, dias_adelante=7)
    print(df_earnings)

    # 5. Tu análisis técnico manual de siempre, sobre los tickers que dieron
    #    score alto en df_oportunidades (sin cambios respecto a lo que ya usabas):
    # at.plot_advanced_market_profile(ticker='TAL', from_date="2025-01-01", vwap_window=15, price_color="navy")
    # at.plot_advanced_market_profile_visual_performance("DINEB.MX", from_date="2025-01-01", mark_high_vol_days=True)

    # 6. Prompt de síntesis final -> Gemini (junta todo en una lectura narrada)
    texto_volumen = "Volumen Muy Alto (Foco de Mercado) (X 2.69 del promedio). Subida con Convicción..."  # copia/pega la salida real de tu función
    prompt = construir_prompt_sintesis_forIA(df_oportunidades, texto_volumen, df_earnings)
    respuesta = client.models.generate_content(model=MODEL, contents=prompt)
    print(respuesta.text)