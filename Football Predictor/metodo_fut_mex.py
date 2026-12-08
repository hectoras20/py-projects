
"""Partidos directos entre dos equipos (cualquier liga, incluida la Liga MX) en un DataFrame.

Fuente: API-Football con un plan que cubra la liga que te interesa.
Clave: variable de entorno API_FOOTBALL_KEY o parámetro clave_api.

Cuidado de peticiones:
  * Presupuesto máximo (max_peticiones): el script se detiene ANTES de excederlo.
  * Estadísticas + alineaciones de hasta 20 partidos en UNA sola petición (fixtures?ids=...).
  * Caché en memoria: si repites cargar(), no vuelve a pedir lo ya descargado.
  * Cada petición imprime cuántas llevas y cuántas te quedan en el día (según la API).

Costo típico de cargar(ultimos=10) con ids de equipo conocidos: 1 (historial) + 1 (detalle) = 2.
Con búsqueda de nombres: +2.

Columnas: partido_id, fecha, competicion, estadio, equipo_1, equipo_2, local_equipo_1,
goles_1, goles_2, corners_1, corners_2, tiros_arco_1, tiros_arco_2,
dt_1, dt_2, formacion_1, formacion_2, estilo_1, estilo_2.
estilo_*: Ofensivo / Equilibrado / Defensivo, deducido de la formación (ver clasificar_formacion).
equipo_1 y equipo_2 son SIEMPRE los que tú indicas, sin importar quién fue local.
"""
import os
import time
import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats

URL_BASE = "https://v3.football.api-sports.io"
PAUSA_MINIMA = 0.3  # Segundos entre peticiones. Súbela si tu plan tiene un límite por minuto bajo.
MAX_IDS_POR_PETICION = 20  # Máximo de partidos por petición en fixtures?ids=.
ESTADOS_TERMINADO = ("FT", "AET", "PEN")  # Terminado: reglamentario, prórroga o penales.
_ultima_peticion = [0.0]  # Momento de la última petición.
UMBRAL_DEFENSAS_DEFENSIVO = 5  # Línea de 5 o más defensas (5-3-2, 5-4-1) => Defensivo.
UMBRAL_DELANTEROS_OFENSIVO = 3  # 3 o más delanteros (4-3-3, 3-4-3) => Ofensivo.


# %% FUNCIONES DE CONSULTA

# Hacer una petición contando el presupuesto, con pausa y reintento ante un 429.
def consultar_api(endpoint, parametros, clave, control, intentos=3):  # control: dict con usadas, maximo, restantes_dia.
    if not clave:  # Comprueba que exista una clave.
        raise ValueError("Falta la clave: define API_FOOTBALL_KEY o pásala como clave_api.")  # Explica cómo resolverlo.
    for intento in range(intentos):  # Reintenta solo ante un 429.
        if control["usadas"] >= control["maximo"]:  # Revisa el presupuesto ANTES de gastar.
            raise ValueError(f"Presupuesto agotado: {control['usadas']}/{control['maximo']} peticiones. Sube max_peticiones si quieres continuar.")  # Se detiene.
        espera = PAUSA_MINIMA - (time.time() - _ultima_peticion[0])  # Tiempo que falta desde la última.
        if espera > 0:  # Si fue muy reciente, espera.
            time.sleep(espera)  # Pausa entre peticiones.
        respuesta = requests.get(f"{URL_BASE}/{endpoint}", headers={"x-apisports-key": clave}, params=parametros, timeout=30)  # Petición.
        control["usadas"] += 1  # Cuenta la petición.
        _ultima_peticion[0] = time.time()  # Registra el momento.
        restantes = respuesta.headers.get("x-ratelimit-requests-remaining")  # Cuota diaria restante informada por la API.
        if restantes is not None:  # Solo si la API la envía.
            control["restantes_dia"] = restantes  # Guarda el dato.
        print(f"[{control['usadas']}/{control['maximo']}] {endpoint} {parametros}" + (f" | restantes hoy: {restantes}" if restantes is not None else ""))  # Seguimiento.
        if respuesta.status_code == 429:  # Demasiadas peticiones por minuto.
            if intento < intentos - 1:  # Aún quedan reintentos.
                print("429: esperando 65 s...")  # Informa la pausa.
                time.sleep(65)  # Espera a que se reinicie la ventana.
                continue  # Reintenta.
            raise ValueError("Límite de peticiones excedido tras varios reintentos.")  # Rendición.
        respuesta.raise_for_status()  # Detiene ante otros errores HTTP.
        cuerpo = respuesta.json()  # Convierte a diccionario.
        if cuerpo.get("errors"):  # La API reporta errores aquí (plan, clave, parámetros...).
            raise ValueError(f"La API devolvió errores: {cuerpo['errors']}")  # Muestra el motivo.
        return cuerpo.get("response", [])  # Lista de resultados.
    raise ValueError("No se pudo completar la consulta.")  # Agotó los reintentos.


# Buscar el id de un equipo por nombre (1 petición).
def buscar_equipo(nombre, clave, control):  # nombre: p. ej. "Club America".
    resultados = consultar_api("teams", {"search": nombre}, clave, control)  # Busca por texto.
    if not resultados:  # Comprueba que exista al menos una.
        raise ValueError(f"No se encontró ningún equipo con el nombre: {nombre}")  # Pide revisar el nombre.
    equipos = [r["team"] for r in resultados]  # Datos básicos de cada candidato.
    exactos = [e for e in equipos if e["name"].lower() == nombre.lower()]  # Prefiere coincidencia exacta.
    elegido = (exactos or equipos)[0]  # Si no hay exacta, toma la primera.
    if len(equipos) > 1:  # Avisa si hubo varias opciones.
        print(f"  '{nombre}': candidatos {[(e['name'], e['id']) for e in equipos]}. Elegido: {elegido['name']} ({elegido['id']}).")  # Transparencia.
    return elegido["id"], elegido["name"]  # Id y nombre oficial.


# Obtener el historial directo básico (1 petición): ids, fecha, marcador y estadio.
def consultar_historial(id_1, id_2, clave, control, liga=None, temporada=None, desde=None, hasta=None, ultimos=None):  # Filtros opcionales.
    parametros = {"h2h": f"{id_1}-{id_2}", "status": "-".join(ESTADOS_TERMINADO)}  # Solo partidos terminados.
    for nombre, valor in [("league", liga), ("season", temporada), ("from", desde), ("to", hasta)]:  # Filtros en el servidor ('last' no existe en el plan gratuito; ultimos se aplica abajo en Python).
        if valor is not None:  # Solo añade los que se usan.
            parametros[nombre] = valor  # Reduce el tamaño de la respuesta.
    partidos = consultar_api("fixtures/headtohead", parametros, clave, control)  # Petición única.
    partidos = [p for p in partidos if p["fixture"]["status"]["short"] in ESTADOS_TERMINADO]  # Seguro adicional.
    partidos = sorted(partidos, key=lambda p: p["fixture"]["date"])  # Orden cronológico.
    return partidos[-ultimos:] if ultimos else partidos  # Recorta por si la API devolvió más.


# Obtener estadísticas y alineaciones de VARIOS partidos con una sola petición por bloque de 20.
def consultar_detalle(ids, clave, control):  # ids: lista de ids de partido.
    salida = {}  # id de partido -> {"stats": ..., "alin": ...}
    for i in range(0, len(ids), MAX_IDS_POR_PETICION):  # Procesa por bloques.
        bloque = ids[i:i + MAX_IDS_POR_PETICION]  # Hasta 20 ids.
        respuesta = consultar_api("fixtures", {"ids": "-".join(str(x) for x in bloque)}, clave, control)  # Una petición.
        for partido in respuesta:  # Un elemento por partido.
            salida[partido["fixture"]["id"]] = {  # Extrae lo necesario.
                "stats": extraer_estadisticas(partido.get("statistics") or []),  # Esquinas y tiros al arco.
                "alin": extraer_alineaciones(partido.get("lineups") or []),  # DT, formación y once.
            }
    return salida  # Diccionario de detalles.


# Obtener el detalle partido por partido (2 peticiones por partido): sirve en el plan gratuito.
def consultar_detalle_individual(ids, clave, control, cache):  # cache: dict id -> {"stats": ..., "alin": ...}, se llena sobre la marcha.
    for pid in ids:  # Un partido a la vez.
        parcial = cache.setdefault(pid, {})  # Conserva lo ya obtenido si algo falla después.
        if "stats" not in parcial:  # Solo pide lo que falta.
            parcial["stats"] = extraer_estadisticas(consultar_api("fixtures/statistics", {"fixture": pid}, clave, control))  # Esquinas y tiros.
        if "alin" not in parcial:  # Solo pide lo que falta.
            parcial["alin"] = extraer_alineaciones(consultar_api("fixtures/lineups", {"fixture": pid}, clave, control))  # DT, formación y once.
    return cache  # Cache actualizada.


# %% FUNCIONES DE EXTRACCIÓN Y CONSTRUCCIÓN

# Convertir un valor de estadística (None, entero, "55%") en número.
def a_numero(valor):  # Las estadísticas pueden venir vacías o como texto.
    if valor is None:  # Dato no publicado.
        return np.nan  # Faltante, no cero.
    return pd.to_numeric(str(valor).replace("%", ""), errors="coerce")  # Número o NaN.


# Obtener esquinas y tiros al arco por equipo.
def extraer_estadisticas(bloques):  # bloques: lista "statistics" de un partido.
    salida = {}  # id de equipo -> métricas.
    for bloque in bloques:  # Un bloque por equipo.
        valores = {e["type"]: e["value"] for e in bloque["statistics"]}  # Tipo -> valor.
        salida[bloque["team"]["id"]] = {"corners": a_numero(valores.get("Corner Kicks")), "tiros_arco": a_numero(valores.get("Shots on Goal"))}  # Solo lo pedido.
    return salida  # Diccionario por equipo.


# Obtener director técnico y formación por equipo.
def extraer_alineaciones(bloques):  # bloques: lista "lineups" de un partido.
    salida = {}  # id de equipo -> datos.
    for bloque in bloques:  # Un bloque por equipo.
        salida[bloque["team"]["id"]] = {"dt": (bloque.get("coach") or {}).get("name"), "formacion": bloque.get("formation")}  # Solo DT y formación.
    return salida  # Diccionario por equipo.


# Construir una fila orientada al equipo 1 y al equipo 2.
def construir_fila(partido, id_1, id_2, detalle=None):  # detalle puede ser None si no se pidió.
    detalle = detalle or {}  # Evita errores al buscar claves.
    lado_1, lado_2 = ("home", "away") if partido["teams"]["home"]["id"] == id_1 else ("away", "home")  # Orienta según el equipo 1.
    stats, alin = detalle.get("stats", {}), detalle.get("alin", {})  # Pueden faltar si el detalle quedó incompleto.
    s1, s2 = stats.get(id_1, {}), stats.get(id_2, {})  # Estadísticas.
    a1, a2 = alin.get(id_1, {}), alin.get(id_2, {})  # Alineaciones.
    return {  # Registro del partido.
        "partido_id": str(partido["fixture"]["id"]),  # Identificador único.
        "fecha": partido["fixture"]["date"],  # Fecha ISO publicada por la fuente.
        "competicion": partido["league"]["name"],  # Torneo.
        "estadio": (partido["fixture"].get("venue") or {}).get("name"),  # Estadio.
        "equipo_1": partido["teams"][lado_1]["name"], "equipo_2": partido["teams"][lado_2]["name"],  # Nombres.
        "local_equipo_1": int(lado_1 == "home"),  # 1 si el equipo 1 fue local.
        "goles_1": partido["goals"][lado_1], "goles_2": partido["goals"][lado_2],  # Goles.
        "corners_1": s1.get("corners", np.nan), "corners_2": s2.get("corners", np.nan),  # Esquinas.
        "tiros_arco_1": s1.get("tiros_arco", np.nan), "tiros_arco_2": s2.get("tiros_arco", np.nan),  # Tiros al arco.
        "dt_1": a1.get("dt"), "dt_2": a2.get("dt"),  # Directores técnicos.
        "formacion_1": a1.get("formacion"), "formacion_2": a2.get("formacion"),  # Esquemas.
    }


# Clasificar la formación como Ofensivo, Equilibrado o Defensivo (regla simple y editable).
def clasificar_formacion(formacion):  # formacion: texto como "4-3-3" (defensas-...-delanteros).
    if not isinstance(formacion, str):  # Sin dato publicado.
        return None  # No se inventa un estilo.
    try:  # Convierte "4-2-3-1" en [4, 2, 3, 1].
        lineas = [int(n) for n in formacion.split("-")]  # Jugadores por línea.
    except ValueError:  # Formato inesperado.
        return None  # No clasificable.
    if len(lineas) < 3 or sum(lineas) != 10:  # Deben sumar los 10 jugadores de campo.
        return None  # Formato no válido.
    defensas, delanteros = lineas[0], lineas[-1]  # Primera y última línea.
    if defensas >= UMBRAL_DEFENSAS_DEFENSIVO:  # Línea de cinco atrás.
        return "Defensivo"  # Prioriza no recibir goles.
    if len(lineas) == 3 and defensas == 4 and delanteros == 1:  # 4-5-1: un solo punta y mediocampo muy poblado.
        return "Defensivo"  # Esquema cauteloso.
    if delanteros >= UMBRAL_DELANTEROS_OFENSIVO:  # Tres o más puntas.
        return "Ofensivo"  # Prioriza atacar.
    return "Equilibrado"  # 4-4-2, 4-2-3-1, 3-5-2, 4-1-4-1...


# Dar tipos correctos y ordenar.
def preparar_tabla(filas):  # filas: lista de diccionarios de construir_fila.
    df = pd.DataFrame(filas)  # Crea la tabla.
    df["fecha"] = pd.to_datetime(df["fecha"], utc=True).dt.tz_localize(None)  # Fecha sin zona horaria.
    for columna in ["goles_1", "goles_2", "corners_1", "corners_2", "tiros_arco_1", "tiros_arco_2"]:  # Cantidades.
        df[columna] = pd.to_numeric(df[columna], errors="coerce")  # Texto a número.
    df = df.drop_duplicates("partido_id").sort_values("fecha").reset_index(drop=True)  # Deduplica y ordena.
    df["estilo_1"] = df["formacion_1"].map(clasificar_formacion)  # Estilo del equipo 1 según su formación.
    df["estilo_2"] = df["formacion_2"].map(clasificar_formacion)  # Estilo del equipo 2 según su formación.
    return df  # Tabla lista.


# %% FUNCIONES DE ANÁLISIS Y GRÁFICAS

ETIQUETAS = {"corners": "Tiros de esquina totales", "tiros_arco": "Tiros al arco totales", "goles": "Goles totales"}  # Nombres para los ejes.


# Regresión lineal simple entre los totales (equipo 1 + equipo 2) de dos variables.
def calcular_regresion_totales(df, base_x="corners", base_y="tiros_arco"):  # base_x/base_y: prefijo de columna (corners, tiros_arco, goles).
    if base_x == base_y:  # Evita una regresión trivial.
        raise ValueError("Elige dos variables distintas.")  # Explica el problema.
    columnas = [f"{base}_{k}" for base in (base_x, base_y) for k in (1, 2)]  # Columnas de ambos equipos.
    faltan = [c for c in columnas if c not in df.columns]  # Revisa que existan.
    if faltan:  # Detecta nombres inexistentes.
        raise ValueError(f"Faltan columnas: {faltan}")  # Informa cuáles.
    datos = df[["fecha"] + columnas].dropna().copy()  # Solo partidos con las 4 cantidades completas.
    if len(df) - len(datos):  # Informa partidos sin estadísticas.
        print(f"Se excluyeron {len(df) - len(datos)} partido(s) sin estadísticas completas.")  # Transparencia.
    datos["x"] = datos[f"{base_x}_1"] + datos[f"{base_x}_2"]  # Total de ambos equipos en X.
    datos["y"] = datos[f"{base_y}_1"] + datos[f"{base_y}_2"]  # Total de ambos equipos en Y.
    n = len(datos)  # Partidos usados.
    if n < 3:  # Mínimo para calcular una recta con p-valor.
        raise ValueError(f"Solo hay {n} partido(s) con datos completos; se necesitan al menos 3.")  # Explica el límite.
    if datos["x"].nunique() < 2 or datos["y"].nunique() < 2:  # Variable constante.
        raise ValueError("Una de las variables es constante; no se puede ajustar una recta.")  # Explica el motivo.
    ajuste = stats.linregress(datos["x"], datos["y"])  # OLS simple.
    r = float(ajuste.rvalue)  # Correlación de Pearson.
    limites, etiquetas = [0.10, 0.30, 0.50, 0.70], ["muy pequeña", "débil", "moderada", "fuerte", "muy fuerte"]  # Bandas orientativas.
    grado = etiquetas[sum(abs(r) >= limite for limite in limites)]  # Clasifica |r|.
    resultado = {"base_x": base_x, "base_y": base_y, "n": n, "x": datos["x"].to_numpy(), "y": datos["y"].to_numpy(),  # Datos usados.
                 "x_media": datos["x"].mean(), "x_std": datos["x"].std(), "y_media": datos["y"].mean(), "y_std": datos["y"].std(),  # std muestral (n-1).
                 "alpha": float(ajuste.intercept), "beta": float(ajuste.slope), "r": r, "r2": r ** 2, "p_valor": float(ajuste.pvalue), "magnitud": grado}  # Recta y ajuste.
    print(f"\nREGRESIÓN LINEAL: Y = {ETIQUETAS.get(base_y, base_y)} | X = {ETIQUETAS.get(base_x, base_x)} | n={n}")  # Identifica variables.
    print(f"X: media={resultado['x_media']:.2f}, desv. est.={resultado['x_std']:.2f} | Y: media={resultado['y_media']:.2f}, desv. est.={resultado['y_std']:.2f}")  # Descriptivos.
    print(f"Y = {resultado['alpha']:.3f} + {resultado['beta']:.3f}·X | r={r:.3f} | R²={r ** 2:.3f} | p-valor={resultado['p_valor']:.4f}")  # Resultados.
    print(f"Asociación lineal {'positiva' if r > 0 else 'negativa'}, de magnitud {grado}. R² = proporción de la variación de Y que describe la recta.")  # Lectura.
    print("Correlación no implica causalidad. " + ("Con menos de 10 partidos la recta es muy inestable." if n < 10 else ""))  # Límites.
    return resultado  # Devuelve métricas reutilizables.


# Dibujar la regresión con media, desviación estándar, r y R² dentro de la figura.
def graficar_regresion_totales(df, base_x="corners", base_y="tiros_arco", equipo=None):  # equipo: usa solo los partidos de ese equipo.
    if equipo is not None:  # Filtro opcional.
        df = filtrar_por_equipo(df, equipo)  # Partidos donde participa ese equipo.
    res = calcular_regresion_totales(df, base_x, base_y)  # Métricas de la regresión.
    x, y = res["x"], res["y"]  # Datos.
    et_x, et_y = ETIQUETAS.get(base_x, base_x), ETIQUETAS.get(base_y, base_y)  # Etiquetas.
    fig, ax = plt.subplots(figsize=(8.5, 6.5))  # Crea la figura.
    ax.axvspan(res["x_media"] - res["x_std"], res["x_media"] + res["x_std"], color="tab:blue", alpha=.08)  # Banda ±1 desv. est. de X.
    ax.axhspan(res["y_media"] - res["y_std"], res["y_media"] + res["y_std"], color="tab:orange", alpha=.08)  # Banda ±1 desv. est. de Y.
    ax.axvline(res["x_media"], color="tab:blue", ls="--", lw=1.2, label=f"Media X = {res['x_media']:.2f}")  # Media de X.
    ax.axhline(res["y_media"], color="tab:orange", ls="--", lw=1.2, label=f"Media Y = {res['y_media']:.2f}")  # Media de Y.
    ax.scatter(x, y, s=60, alpha=.7, color="tab:gray", edgecolor="black", zorder=3)  # Un punto por partido.
    xs = np.linspace(x.min(), x.max(), 100)  # Rango de la recta.
    ax.plot(xs, res["alpha"] + res["beta"] * xs, color="green", lw=2, label="Recta OLS", zorder=4)  # Recta ajustada.
    texto = (f"X = {et_x}\nY = {et_y}\nn = {res['n']} partidos\n"  # Variables y muestra.
             f"r = {res['r']:.3f}   R² = {res['r2']:.3f}\np-valor = {res['p_valor']:.4f}\n"  # Ajuste.
             f"Y = {res['alpha']:.2f} + {res['beta']:.2f}·X\n"  # Ecuación.
             f"X: media {res['x_media']:.2f} | desv. est. {res['x_std']:.2f}\n"  # Descriptivos de X.
             f"Y: media {res['y_media']:.2f} | desv. est. {res['y_std']:.2f}\n(bandas = ±1 desv. est.)")  # Descriptivos de Y.
    arriba_izq = res["r"] >= 0  # Coloca el cuadro donde suele haber menos puntos.
    ax.text(0.02 if arriba_izq else 0.98, 0.98, texto, transform=ax.transAxes, va="top", ha="left" if arriba_izq else "right", fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=.92), zorder=5)  # Cuadro con estadísticas.
    pares = df[["equipo_1", "equipo_2"]].drop_duplicates()  # Cruces distintos presentes en la tabla.
    equipos = f"{pares['equipo_1'].iloc[0]} vs {pares['equipo_2'].iloc[0]}" if len(pares) == 1 else (f"Partidos de {equipo}" if equipo else f"{len(pares)} cruces")  # Título según el contenido.
    ax.set(title=f"{equipos}\nRegresión lineal: {et_y} vs {et_x}", xlabel=f"X: {et_x} (ambos equipos)", ylabel=f"Y: {et_y} (ambos equipos)")  # Títulos y ejes.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # Enteros en X.
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # Enteros en Y.
    ax.legend(loc="lower right" if arriba_izq else "lower left", fontsize=9)  # Leyenda de medias y recta.
    ax.grid(alpha=.3)  # Facilita leer valores.
    fig.tight_layout()  # Evita recortes.
    plt.show()  # Muestra la figura.
    return res, fig  # Métricas y figura.


# Contar resultados de cada equipo según jugó de local o de visitante.
def calcular_localia(df):  # df sale de preparar_tabla.
    datos = df.dropna(subset=["goles_1", "goles_2"])  # Necesita marcadores completos.
    if datos.empty:  # Evita una tabla vacía.
        raise ValueError("No hay marcadores completos.")  # Explica el problema.
    partes = []  # Una tabla por equipo.
    for k, otro, local in ((1, 2, datos["local_equipo_1"]), (2, 1, 1 - datos["local_equipo_1"])):  # El equipo 2 es local cuando el 1 no lo fue.
        dif = datos[f"goles_{k}"] - datos[f"goles_{otro}"]  # Margen visto desde cada equipo.
        resultado = np.select([dif > 0, dif < 0], ["Ganó", "Perdió"], default="Empató")  # Etiqueta el resultado.
        partes.append(pd.DataFrame({"equipo": datos[f"equipo_{k}"].to_numpy(), "condicion": np.where(local == 1, "Local", "Visitante"), "resultado": resultado}))  # Tabla larga.
    largo = pd.concat(partes, ignore_index=True)  # Une ambos equipos.
    tabla = pd.crosstab([largo["equipo"], largo["condicion"]], largo["resultado"])  # Cuenta combinaciones.
    return tabla.reindex(columns=["Ganó", "Empató", "Perdió"], fill_value=0)  # Orden fijo de columnas.


# Dibujar barras apiladas de resultados: local vs visitante, un panel por equipo.
def graficar_localia(df, equipos=None):  # equipos: lista opcional de nombres; por defecto todos.
    tabla = calcular_localia(df)  # Conteos.
    if equipos is None:  # Sin selección, usa todos los equipos de la tabla.
        equipos = list(tabla.index.get_level_values(0).unique())  # Todos los equipos.
    else:  # Con selección, resuelve cada nombre.
        equipos = [resolver_equipo(df, e) for e in equipos]  # Tolera mayúsculas y nombres parciales.
        tabla = tabla.loc[equipos]  # Conserva solo esos equipos.
    colores = {"Ganó": "green", "Empató": "gray", "Perdió": "red"}  # Verde, gris y rojo.
    fig, ejes = plt.subplots(1, len(equipos), figsize=(5.5 * len(equipos), 5.5), sharey=True)  # Un panel por equipo.
    for ax, equipo in zip(np.atleast_1d(ejes), equipos):  # Dibuja cada equipo.
        sub = tabla.loc[equipo].reindex(["Local", "Visitante"], fill_value=0)  # Garantiza ambas barras.
        base = np.zeros(len(sub))  # Altura acumulada.
        for resultado, color in colores.items():  # Apila victoria, empate y derrota.
            ax.bar(sub.index, sub[resultado], bottom=base, color=color, edgecolor="white", label=resultado)  # Segmento.
            for i, valor in enumerate(sub[resultado]):  # Escribe el conteo dentro del segmento.
                if valor > 0:  # Omite segmentos vacíos.
                    ax.text(i, base[i] + valor / 2, str(valor), ha="center", va="center", color="white", fontweight="bold")  # Número.
            base = base + sub[resultado].to_numpy()  # Actualiza la base.
        total_local = int(sub.loc["Local"].sum())  # Partidos como local.
        ganados = int(sub.loc["Local", "Ganó"])  # Victorias como local.
        pct = f"{100 * ganados / total_local:.0f}%" if total_local else "sin partidos"  # Porcentaje.
        ax.set_title(f"{equipo}\nComo local ganó {ganados} de {total_local} ({pct})")  # Resumen del panel.
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # Conteos enteros.
        ax.grid(axis="y", alpha=.3)  # Facilita leer.
    np.atleast_1d(ejes)[0].set_ylabel("Número de partidos")  # Eje Y.
    np.atleast_1d(ejes)[-1].legend(title="Resultado")  # Leyenda única.
    fig.suptitle("Resultado según localía (enfrentamientos directos)")  # Título general.
    fig.tight_layout()  # Evita recortes.
    print("\nLOCALÍA: cada barra suma los partidos del equipo en esa condición; el color indica el resultado de ESE equipo.")  # Explica la lectura.
    print(tabla.to_string())  # Tabla exacta.
    print("Pocos partidos limitan la conclusión: la ventaja de local no se demuestra con una muestra pequeña.")  # Advertencia.
    plt.show()  # Muestra la figura.
    return tabla, fig  # Tabla y figura.


# Encontrar el nombre exacto de un equipo dentro de la tabla (tolera mayúsculas y nombres parciales).
def resolver_equipo(df, equipo):  # equipo: p. ej. "america" o "Club America".
    nombres = list(pd.unique(pd.concat([df["equipo_1"], df["equipo_2"]])))  # Equipos presentes.
    for nombre in nombres:  # Primero coincidencia exacta.
        if nombre.lower() == equipo.lower():  # Ignora mayúsculas.
            return nombre  # Nombre oficial.
    parciales = [n for n in nombres if equipo.lower() in n.lower()]  # Luego coincidencia parcial.
    if len(parciales) == 1:  # Solo si no hay ambigüedad.
        return parciales[0]  # Nombre oficial.
    raise ValueError(f"No encontré '{equipo}'. Equipos disponibles: {nombres}")  # Muestra las opciones.


# Quedarse con los partidos donde participa un equipo (como equipo_1 o como equipo_2).
def filtrar_por_equipo(df, equipo):  # Mantiene el formato original de la tabla.
    nombre = resolver_equipo(df, equipo)  # Nombre exacto.
    return df[(df["equipo_1"] == nombre) | (df["equipo_2"] == nombre)].reset_index(drop=True)  # Filas del equipo.


# Reordenar la tabla desde la perspectiva de UN equipo: sus datos vs los de su rival.
def vista_equipo(df, equipo):  # Columnas sin _1/_2: "favor" es del equipo, "contra" es del rival.
    nombre = resolver_equipo(df, equipo)  # Nombre exacto.
    partes = []  # Una parte por posición (equipo_1 o equipo_2).
    for k, otro in ((1, 2), (2, 1)):  # Revisa ambas posiciones.
        sub = df[df[f"equipo_{k}"] == nombre]  # Partidos donde el equipo ocupa esa posición.
        if sub.empty:  # Nada que añadir.
            continue  # Pasa a la otra posición.
        partes.append(pd.DataFrame({  # Construye la vista.
            "partido_id": sub["partido_id"], "fecha": sub["fecha"], "competicion": sub["competicion"], "estadio": sub["estadio"],  # Datos del partido.
            "equipo": nombre, "rival": sub[f"equipo_{otro}"],  # Quién es quién.
            "local": sub["local_equipo_1"] if k == 1 else 1 - sub["local_equipo_1"],  # 1 si el equipo fue local.
            "goles_favor": sub[f"goles_{k}"], "goles_contra": sub[f"goles_{otro}"],  # Goles.
            "corners_favor": sub[f"corners_{k}"], "corners_contra": sub[f"corners_{otro}"],  # Esquinas.
            "tiros_arco_favor": sub[f"tiros_arco_{k}"], "tiros_arco_contra": sub[f"tiros_arco_{otro}"],  # Tiros al arco.
            "dt": sub[f"dt_{k}"], "dt_rival": sub[f"dt_{otro}"],  # Directores técnicos.
            "formacion": sub[f"formacion_{k}"], "formacion_rival": sub[f"formacion_{otro}"],  # Formaciones.
            "estilo": sub[f"estilo_{k}"], "estilo_rival": sub[f"estilo_{otro}"],  # Estilos.
        }))
    vista = pd.concat(partes, ignore_index=True).sort_values("fecha").reset_index(drop=True)  # Une y ordena.
    vista["dif_goles"] = vista["goles_favor"] - vista["goles_contra"]  # Margen del equipo.
    vista["resultado"] = np.select([vista["dif_goles"] > 0, vista["dif_goles"] < 0], ["Ganó", "Perdió"], default="Empató")  # Resultado.
    return vista  # Tabla desde la perspectiva del equipo.


# Crear una vista por cada equipo presente en la tabla.
def separar_por_equipo(df):  # Devuelve {nombre_equipo: DataFrame}.
    nombres = list(pd.unique(pd.concat([df["equipo_1"], df["equipo_2"]])))  # Todos los equipos.
    return {nombre: vista_equipo(df, nombre) for nombre in nombres}  # Una vista por equipo.


# Cruzar estilo (según formación) con resultado, por equipo.
def calcular_estilos(df):  # Responde: ¿cómo les va según el estilo con el que salen?
    datos = df.dropna(subset=["goles_1", "goles_2"])  # Necesita marcadores completos.
    if datos.empty:  # Evita una tabla vacía.
        raise ValueError("No hay marcadores completos.")  # Explica el problema.
    partes = []  # Una tabla por posición.
    for k, otro in ((1, 2), (2, 1)):  # Ambos equipos.
        dif = datos[f"goles_{k}"] - datos[f"goles_{otro}"]  # Margen visto desde cada equipo.
        resultado = np.select([dif > 0, dif < 0], ["Ganó", "Perdió"], default="Empató")  # Resultado.
        partes.append(pd.DataFrame({"equipo": datos[f"equipo_{k}"].to_numpy(), "estilo": datos[f"estilo_{k}"].fillna("Sin dato").to_numpy(), "resultado": resultado}))  # Tabla larga.
    largo = pd.concat(partes, ignore_index=True)  # Une ambos equipos.
    tabla = pd.crosstab([largo["equipo"], largo["estilo"]], largo["resultado"]).reindex(columns=["Ganó", "Empató", "Perdió"], fill_value=0)  # Conteos.
    tabla["partidos"] = tabla.sum(axis=1)  # Partidos con ese estilo.
    tabla["pct_del_equipo"] = (100 * tabla["partidos"] / tabla.groupby(level=0)["partidos"].transform("sum")).round(0)  # Frecuencia de uso del estilo.
    tabla["pct_victorias"] = (100 * tabla["Ganó"] / tabla["partidos"]).round(0)  # Efectividad con ese estilo.
    print("\nESTILOS: se deducen de la FORMACIÓN inicial (Ofensivo: 3+ delanteros; Defensivo: 5 defensas o 4-5-1; resto: Equilibrado).")  # Explica la regla.
    print(tabla.to_string())  # Tabla exacta.
    print("La formación es un indicio, no el estilo real: un 4-3-3 puede jugar muy replegado. Con pocos partidos, no concluyas nada firme.")  # Advertencia.
    return tabla  # Tabla de estilos.


# %% CLASE
class ExtraccionPartidos:
    """Dados dos equipos, construye un DataFrame con sus partidos directos y controla el gasto de peticiones."""

    def __init__(self, equipo_1, equipo_2, clave_api=None, id_1=None, id_2=None, max_peticiones=10, por_lotes=True):
        if equipo_1.lower() == equipo_2.lower():
            raise ValueError("Selecciona dos equipos diferentes.")
        self.equipo_1 = equipo_1
        self.equipo_2 = equipo_2
        self.id_1 = id_1
        self.id_2 = id_2
        self.clave = ''
        self.control = {"usadas": 0, "maximo": max_peticiones, "restantes_dia": None}
        self._cache_historial = {}  # Parámetros -> lista de partidos.
        self.por_lotes = por_lotes  # True: fixtures?ids= (plan de pago). False: partido por partido (plan gratuito).
        self._cache_detalle = {}  # id de partido -> detalle.
        self.datos = None
        self.regresion = None  # Resultados de la regresión de totales.
        self.localia = None  # Tabla de resultados según localía.
        self.tabla_estilos = None  # Estilo (formación) vs resultado.
        self.por_equipo = None  # Vistas separadas por equipo.
        self.cruces = []  # Cruces cargados: [(equipo_a, equipo_b), ...]
        self.figuras = {}  # Figuras generadas.

    def _comprobar_datos(self):
        if self.datos is None:
            raise ValueError("Primero ejecuta cargar().")

    def peticiones(self):
        """Muestra cuántas peticiones llevas en esta sesión."""
        print(f"Usadas: {self.control['usadas']}/{self.control['maximo']}. Restantes hoy según la API: {self.control['restantes_dia']}.")
        return self.control["usadas"]

    def buscar_equipos(self):
        """Obtiene los ids (omite la búsqueda para los que ya conoces)."""
        if self.id_1 is None:
            self.id_1, self.equipo_1 = buscar_equipo(self.equipo_1, self.clave, self.control)
        if self.id_2 is None:
            self.id_2, self.equipo_2 = buscar_equipo(self.equipo_2, self.clave, self.control)
        return self.id_1, self.id_2

    def cargar(self, ultimos=5, liga=None, temporada=None, desde=None, hasta=None, con_detalle=True):
        """liga: id de la liga (Liga MX = 262). con_detalle=False solo trae marcador, fecha y estadio."""
        if liga is not None and temporada is None:  # La API exige season cuando se envía league.
            raise ValueError("Si usas liga=..., también debes indicar temporada=... (p. ej. 2023). O quita liga y filtra después por la columna 'competicion'.")
        self.buscar_equipos()
        clave_cache = (self.id_1, self.id_2, ultimos, liga, temporada, desde, hasta)
        if clave_cache not in self._cache_historial:
            self._cache_historial[clave_cache] = consultar_historial(self.id_1, self.id_2, self.clave, self.control, liga, temporada, desde, hasta, ultimos)
        partidos = self._cache_historial[clave_cache]
        if not partidos:
            raise ValueError("La API no devolvió enfrentamientos terminados con esos filtros (revisa liga, temporada y tu plan).")
        if con_detalle:
            faltan = [p["fixture"]["id"] for p in partidos if not {"stats", "alin"} <= set(self._cache_detalle.get(p["fixture"]["id"], {}))]
            if faltan and self.por_lotes:
                print(f"{len(partidos)} partidos; detalle pendiente de {len(faltan)} (por lotes).")
                try:
                    self._cache_detalle.update(consultar_detalle(faltan, self.clave, self.control))
                except ValueError as error:
                    if "Ids" not in str(error):  # Solo se cambia de modo si el bloqueo es del parámetro ids.
                        raise
                    print("Tu plan no permite pedir por lotes; cambio a partido por partido (2 peticiones por partido).")
                    self.por_lotes = False
            if faltan and not self.por_lotes:
                print(f"Detalle individual de {len(faltan)} partido(s): ~{2 * len(faltan)} peticiones (usadas {self.control['usadas']}/{self.control['maximo']}).")
                consultar_detalle_individual(faltan, self.clave, self.control, self._cache_detalle)
            vacios = [p for p in partidos if not self._cache_detalle.get(p["fixture"]["id"], {}).get("alin")]
            if vacios:
                print(f"Aviso: {len(vacios)} partido(s) sin alineaciones/estadísticas en la API (cobertura limitada).")
        filas = [construir_fila(p, self.id_1, self.id_2, self._cache_detalle.get(p["fixture"]["id"])) for p in partidos]
        self.datos = preparar_tabla(filas)
        self.regresion = self.localia = self.tabla_estilos = self.por_equipo = None
        self.cruces = [(self.equipo_1, self.equipo_2)]  # cargar() reinicia la tabla con el cruce base.
        self.figuras = {}
        self.peticiones()
        return self.datos


    def regresion_totales(self, base_x="corners", base_y="tiros_arco", equipo=None):
        """Regresión de los totales (ambos equipos). Por defecto X = esquinas totales, Y = tiros al arco totales.
        equipo="Toluca" usa solo los partidos donde participa ese equipo."""
        self._comprobar_datos()
        self.regresion, self.figuras["regresion"] = graficar_regresion_totales(self.datos, base_x, base_y, equipo)
        return self.regresion

    def grafica_localia(self, equipos=None):
        """Barras apiladas: resultado de cada equipo de local y de visitante. equipos=["Toluca"] para elegir."""
        self._comprobar_datos()
        self.localia, self.figuras["localia"] = graficar_localia(self.datos, equipos)
        return self.localia

    def estilos(self):
        """Estilo (Ofensivo/Equilibrado/Defensivo según la formación) vs resultados, por equipo."""
        self._comprobar_datos()
        self.tabla_estilos = calcular_estilos(self.datos)
        return self.tabla_estilos

    def agregar_cruce(self, equipo_a, equipo_b, id_a=None, id_b=None, **filtros):
        """Añade a self.datos los partidos de OTRO cruce sin borrar lo que ya tienes.
        Comparte presupuesto de peticiones y caché de detalle. **filtros: ultimos, desde, hasta, liga, temporada."""
        self._comprobar_datos()
        nuevo = ExtraccionPartidos(equipo_a, equipo_b, self.clave, id_a, id_b, max_peticiones=self.control["maximo"], por_lotes=self.por_lotes)
        nuevo.control = self.control  # Mismo contador: el presupuesto se acumula.
        nuevo._cache_detalle = self._cache_detalle  # Mismos detalles: no se repiten partidos ya descargados.
        try:
            nuevo.cargar(**filtros)
        finally:
            self.por_lotes = nuevo.por_lotes  # Conserva el modo detectado.
        antes = len(self.datos)
        self.datos = pd.concat([self.datos, nuevo.datos], ignore_index=True).drop_duplicates("partido_id").sort_values("fecha").reset_index(drop=True)
        self.cruces.append((nuevo.equipo_1, nuevo.equipo_2))
        self.regresion = self.localia = self.tabla_estilos = self.por_equipo = None
        print(f"Añadido {nuevo.equipo_1} vs {nuevo.equipo_2}: +{len(self.datos) - antes} partidos. Total en la tabla: {len(self.datos)}.")
        return self.datos

    def vista(self, equipo):
        """Tabla desde la perspectiva de un equipo (columnas *_favor / *_contra)."""
        self._comprobar_datos()
        return vista_equipo(self.datos, equipo)

    def separar(self):
        """Una vista por cada equipo presente en la tabla: {nombre: DataFrame}."""
        self._comprobar_datos()
        self.por_equipo = separar_por_equipo(self.datos)
        print({nombre: len(v) for nombre, v in self.por_equipo.items()}, "(partidos por equipo)")
        return self.por_equipo


# %% PRUEBA MANUAL
if __name__ == "__main__":
    pd.set_option("display.max_columns", None, "display.width", 250)
    # ids conocidos: América 2287, Toluca 2281, Chivas (Guadalajara Chivas) 2278. por_lotes=False: plan gratuito.
    # Regla: max_peticiones >= 1 + 2 * partidos.
    
    x = ExtraccionPartidos("Guadalajara", "Leon", id_1=2278,id_2=2289, max_peticiones=40, por_lotes=False)
    
    df = x.cargar(ultimos=14)  # Trae todas las competiciones; filtra después por la columna 'competicion'.
    print(df)
    x.grafica_localia()
    x.estilos()
    x.regresion_totales()

    # --- Para añadir otro cruce SIN volver a correr lo anterior (escríbelo en la consola, no en el archivo):
    # x.control["maximo"] = 60                                        # sube el tope de peticiones
    # x.agregar_cruce("Club America", "Guadalajara Chivas", id_a=2287, id_b=2278, ultimos=10)
    # --- Para separar por equipo:
    # x.vista("Toluca")          # una tabla desde la perspectiva de Toluca
    # x.separar()                # {equipo: tabla} de todos los equipos
    
    # x.control["maximo"] = 100   # sube el tope: el contador se comparte
    # df = x.cargar(ultimos=14) 
    # x.agregar_cruce("Tigres", "Cruz Azul", id_a=1145, id_b=2278, ultimos=10)
    
    # x.control["maximo"] = 100      # sube el tope (era 10)
    # df = x.cargar(ultimos=14)     # continúa donde se quedó


'''import requests
r = requests.get("https://v3.football.api-sports.io/teams",
                 headers={"x-apisports-key": x.clave},
                 params={"search": "Monterrey"}, timeout=30).json()
x.control["usadas"] += 1          # cuenta la petición en tu presupuesto
print(r.get("errors"))
for t in r["response"]:
    print(t["team"]["id"], t["team"]["name"])'''
    
    
'''import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

def grafica_goles_historico(df, equipo_x=None, formato_fecha="%d/%m/%y", jitter=0.16):
    a, b = df["equipo_1"].iloc[0], df["equipo_2"].iloc[0]  # a = eje X, b = eje Y
    if equipo_x is not None and equipo_x.lower() == b.lower():
        a, b = b, a  # intercambia los ejes
    elif equipo_x is not None and equipo_x.lower() != a.lower():
        raise ValueError(f"equipo_x debe ser '{a}' o '{b}'")
    d = df[((df["equipo_1"] == a) & (df["equipo_2"] == b)) | ((df["equipo_1"] == b) & (df["equipo_2"] == a))].copy()
    d["gx"] = np.where(d["equipo_1"] == a, d["goles_1"], d["goles_2"])
    d["gy"] = np.where(d["equipo_1"] == a, d["goles_2"], d["goles_1"])
    d["local_x"] = np.where(d["equipo_1"] == a, d["local_equipo_1"], 1 - d["local_equipo_1"])  # 1 si el equipo X fue local
    d = d.dropna(subset=["gx", "gy"]).sort_values("fecha").reset_index(drop=True)
    d["res"] = np.select([d["gx"] > d["gy"], d["gx"] < d["gy"]], ["Ganó", "Perdió"], default="Empató")
    colores = {"Ganó": "green", "Empató": "black", "Perdió": "red"}
    d["px"], d["py"] = d["gx"].astype(float), d["gy"].astype(float)
    for _, g in d.groupby(["gx", "gy"]):  # separa un poco los partidos con el mismo marcador
        if len(g) > 1:
            ang = 2 * np.pi * np.arange(len(g)) / len(g)
            d.loc[g.index, "px"] = g["gx"].to_numpy() + jitter * np.cos(ang)
            d.loc[g.index, "py"] = g["gy"].to_numpy() + jitter * np.sin(ang)
    lim = int(max(d["gx"].max(), d["gy"].max())) + 1
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot([-0.5, lim + 0.6], [-0.5, lim + 0.6], "--", color="gray", alpha=.6, zorder=1)
    for f in d.itertuples():
        ax.scatter(f.px, f.py, s=120, color=colores[f.res], marker="o" if f.local_x == 1 else "^", edgecolor="white", zorder=3)
        ax.annotate(f.fecha.strftime(formato_fecha), (f.px, f.py), xytext=(4, 7), textcoords="offset points",
                    fontsize=8, rotation=45, ha="left", va="bottom")
    n = d["res"].value_counts().reindex(["Ganó", "Empató", "Perdió"], fill_value=0)
    leyenda = [Line2D([0], [0], marker="o", color="none", markerfacecolor=colores[r], markersize=9, label=txt)
               for r, txt in (("Ganó", f"Ganó {a} ({n['Ganó']})"), ("Empató", f"Empate ({n['Empató']})"), ("Perdió", f"Ganó {b} ({n['Perdió']})"))]
    l1 = ax.legend(handles=leyenda, title=f"Resultado respecto a {a}", loc="upper right")
    ax.add_artist(l1)
    nl = int((d["local_x"] == 1).sum())
    sedes = [Line2D([0], [0], marker="o", color="none", markerfacecolor="gray", markersize=9, label=f"{a} de local ({nl})"),
             Line2D([0], [0], marker="^", color="none", markerfacecolor="gray", markersize=9, label=f"{a} de visitante ({len(d) - nl})")]
    ax.legend(handles=sedes, title=f"Sede de {a}", loc="lower right")
    ax.set(title=f"Histórico {a} vs {b}: {len(d)} partidos\n(círculo = {a} local, triángulo = {a} visitante; sobre cada punto: fecha)",
           xlabel=f"Goles de {a} (equipo X)", ylabel=f"Goles de {b} (equipo Y)", xlim=(-0.5, lim + 0.6), ylim=(-0.5, lim + 0.6))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.3)
    fig.tight_layout()
    print(d[["fecha", "competicion", "equipo_1", "goles_1", "goles_2", "equipo_2", "local_equipo_1"]].to_string(index=False))
    plt.show()
    return fig

fig = grafica_goles_historico(x.datos)'''