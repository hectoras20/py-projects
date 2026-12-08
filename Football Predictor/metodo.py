"""Extracción de enfrentamientos directos entre dos equipos a un DataFrame.

Fuente: API-Football (https://www.api-football.com). Requiere una clave API.
Guárdala en la variable de entorno API_FOOTBALL_KEY o pásala al construir la clase.
No se crean CSV ni caché: todo queda en memoria (self.datos).

Columnas del DataFrame (equipo_1 y equipo_2 son SIEMPRE los que tú indicas,
sin importar quién fue local):
    partido_id, fecha, competicion, temporada, estadio,
    equipo_1, equipo_2, local_equipo_1,
    goles_equipo_1, goles_equipo_2,
    corners_equipo_1, corners_equipo_2,
    tiros_arco_equipo_1, tiros_arco_equipo_2,
    dt_equipo_1, dt_equipo_2,
    formacion_equipo_1, formacion_equipo_2,
    alineacion_equipo_1, alineacion_equipo_2,
    resultado_equipo_1, dif_goles

Ejecuta las celdas # %% de abajo por separado en Spyder.
"""
import os
import time
import numpy as np
import pandas as pd
import requests

URL_BASE = "https://v3.football.api-sports.io"
PAUSA_MINIMA = 6.5  # Segundos entre peticiones: el plan gratuito permite 10 por minuto. Con plan de pago puedes bajarla.
_ultima_peticion = [0.0]  # Momento de la última petición (lista para poder modificarla desde la función).
ESTADOS_TERMINADO = ("FT", "AET", "PEN")  # Partido terminado: tiempo reglamentario, prórroga o penales.
COLUMNAS_NUMERICAS = ["goles_equipo_1", "goles_equipo_2", "corners_equipo_1", "corners_equipo_2",
                      "tiros_arco_equipo_1", "tiros_arco_equipo_2", "local_equipo_1"]


# %% FUNCIONES DE CONSULTA A LA API

# Realizar una consulta a la API, una por una, respetando el límite por minuto.
def consultar_api(endpoint, parametros, clave, intentos=4):  # endpoint: p. ej. "teams"; parametros: dict de filtros.
    if not clave:  # Comprueba que exista una clave.
        raise ValueError("Falta la clave: define API_FOOTBALL_KEY o pásala como clave_api.")  # Explica cómo resolverlo.
    cabeceras = {"x-apisports-key": clave}  # Formato de autenticación de api-sports.
    for intento in range(intentos):  # Reintenta solo si se excede el límite por minuto.
        espera = PAUSA_MINIMA - (time.time() - _ultima_peticion[0])  # Tiempo que falta desde la última petición.
        if espera > 0:  # Si fue muy reciente, espera para no superar el límite.
            time.sleep(espera)  # Pausa entre peticiones.
        respuesta = requests.get(f"{URL_BASE}/{endpoint}", headers=cabeceras, params=parametros, timeout=30)  # Hace la petición.
        _ultima_peticion[0] = time.time()  # Registra cuándo se hizo.
        if respuesta.status_code == 429:  # Demasiadas peticiones: se revisa ANTES de raise_for_status.
            if intento < intentos - 1:  # Aún quedan reintentos.
                print("Límite por minuto alcanzado (429); esperando 65 s...")  # Informa la pausa.
                time.sleep(65)  # Espera a que se reinicie la ventana de un minuto.
                continue  # Reintenta la misma consulta.
            raise ValueError("Se agotaron los reintentos por límite de peticiones (¿límite diario alcanzado?).")  # Rendición.
        respuesta.raise_for_status()  # Detiene el análisis ante otros errores HTTP.
        cuerpo = respuesta.json()  # Convierte la respuesta a diccionario.
        errores = cuerpo.get("errors")  # La API reporta errores aquí (lista o dict; vacío si todo va bien).
        if errores:  # Detecta cualquier error reportado.
            if isinstance(errores, dict) and "rateLimit" in errores and intento < intentos - 1:  # Límite por minuto.
                print("Límite por minuto alcanzado; esperando 65 s...")  # Informa la pausa.
                time.sleep(65)  # Espera a que se reinicie la ventana.
                continue  # Reintenta la misma consulta.
            raise ValueError(f"La API devolvió errores: {errores}")  # Muestra el motivo (plan, clave, parámetros, límite diario...).
        return cuerpo.get("response", [])  # Devuelve la lista de resultados.
    raise ValueError("No se pudo completar la consulta.")  # Agotó los reintentos.


# Buscar el id de un equipo por nombre.
def buscar_equipo(nombre, clave):  # nombre: p. ej. "Athletic Club".
    resultados = consultar_api("teams", {"search": nombre}, clave)  # Busca coincidencias por texto.
    if not resultados:  # Comprueba que exista al menos una.
        raise ValueError(f"No se encontró ningún equipo con el nombre: {nombre}")  # Pide revisar el nombre.
    equipos = [r["team"] for r in resultados]  # Extrae los datos básicos de cada candidato.
    exactos = [e for e in equipos if e["name"].lower() == nombre.lower()]  # Prefiere coincidencia exacta.
    elegido = (exactos or equipos)[0]  # Si no hay exacta, toma la primera.
    if len(equipos) > 1:  # Avisa si hubo varias opciones (selecciones, equipos femeninos, filiales...).
        print(f"'{nombre}' tuvo {len(equipos)} candidatos: {[e['name'] for e in equipos]}. Se eligió: {elegido['name']} (id {elegido['id']}).")  # Transparenta la elección.
    return elegido["id"], elegido["name"]  # Devuelve id y nombre oficial.


# Obtener todos los enfrentamientos terminados entre dos ids de equipo.
def consultar_enfrentamientos(id_1, id_2, clave):  # Los ids salen de buscar_equipo.
    partidos = consultar_api("fixtures/headtohead", {"h2h": f"{id_1}-{id_2}"}, clave)  # Historial directo.
    terminados = [p for p in partidos if p["fixture"]["status"]["short"] in ESTADOS_TERMINADO]  # Excluye pendientes/suspendidos.
    return sorted(terminados, key=lambda p: p["fixture"]["date"])  # Orden cronológico.


# Convertir un valor de estadística (None, entero, "55%") en número.
def a_numero(valor):  # Las estadísticas pueden venir vacías o como texto.
    if valor is None:  # Dato no publicado.
        return np.nan  # Se marca como faltante, no como cero.
    return pd.to_numeric(str(valor).replace("%", ""), errors="coerce")  # Texto a número, o NaN.


# Obtener tiros de esquina y tiros a puerta de un partido.
def consultar_estadisticas(partido_id, clave):  # Una consulta por partido.
    respuesta = consultar_api("fixtures/statistics", {"fixture": partido_id}, clave)  # Estadísticas por equipo.
    salida = {}  # Se indexa por id de equipo.
    for bloque in respuesta:  # Un bloque por equipo.
        valores = {e["type"]: e["value"] for e in bloque["statistics"]}  # Tipo -> valor.
        salida[bloque["team"]["id"]] = {  # Guarda solo lo solicitado.
            "corners": a_numero(valores.get("Corner Kicks")),  # Tiros de esquina.
            "tiros_arco": a_numero(valores.get("Shots on Goal")),  # Tiros al arco.
        }
    return salida  # Diccionario id_equipo -> métricas.


# Obtener director técnico, formación y alineación titular de un partido.
def consultar_alineaciones(partido_id, clave):  # Una consulta por partido.
    respuesta = consultar_api("fixtures/lineups", {"fixture": partido_id}, clave)  # Alineaciones de ambos equipos.
    salida = {}  # Se indexa por id de equipo.
    for bloque in respuesta:  # Un bloque por equipo.
        titulares = [f"{j['player']['name']} ({j['player'].get('pos') or '?'})" for j in bloque.get("startXI", [])]  # Nombre y posición.
        salida[bloque["team"]["id"]] = {  # Reúne los campos de interés.
            "dt": (bloque.get("coach") or {}).get("name"),  # Director técnico (puede faltar).
            "formacion": bloque.get("formation"),  # Esquema táctico, p. ej. 4-2-3-1.
            "alineacion": ", ".join(titulares) if titulares else None,  # Once inicial como texto.
        }
    return salida  # Diccionario id_equipo -> datos.


# %% FUNCIONES DE CONSTRUCCIÓN Y PREPARACIÓN DE LA TABLA

# Construir una fila orientada al equipo 1 y al equipo 2.
def construir_fila(partido, id_1, id_2, stats=None, alin=None):  # stats/alin pueden ser None si no se pidió detalle.
    stats, alin = stats or {}, alin or {}  # Evita errores al buscar claves.
    local_id = partido["teams"]["home"]["id"]  # Id del equipo local en ese partido.
    lado_1, lado_2 = ("home", "away") if local_id == id_1 else ("away", "home")  # Orienta según el equipo 1.
    s1, s2 = stats.get(id_1, {}), stats.get(id_2, {})  # Estadísticas de cada equipo.
    a1, a2 = alin.get(id_1, {}), alin.get(id_2, {})  # Alineaciones de cada equipo.
    return {  # Registro del partido.
        "partido_id": str(partido["fixture"]["id"]),  # Identificador único.
        "fecha": partido["fixture"]["date"],  # Fecha ISO publicada por la fuente.
        "competicion": partido["league"]["name"],  # Torneo.
        "temporada": partido["league"]["season"],  # Año de inicio de la temporada.
        "estadio": (partido["fixture"].get("venue") or {}).get("name"),  # Estadio donde se jugó.
        "equipo_1": partido["teams"][lado_1]["name"],  # Nombre del equipo 1.
        "equipo_2": partido["teams"][lado_2]["name"],  # Nombre del equipo 2.
        "local_equipo_1": int(lado_1 == "home"),  # 1 si el equipo 1 fue local.
        "goles_equipo_1": partido["goals"][lado_1],  # Goles del equipo 1.
        "goles_equipo_2": partido["goals"][lado_2],  # Goles del equipo 2.
        "corners_equipo_1": s1.get("corners", np.nan),  # Esquinas del equipo 1.
        "corners_equipo_2": s2.get("corners", np.nan),  # Esquinas del equipo 2.
        "tiros_arco_equipo_1": s1.get("tiros_arco", np.nan),  # Tiros al arco del equipo 1.
        "tiros_arco_equipo_2": s2.get("tiros_arco", np.nan),  # Tiros al arco del equipo 2.
        "dt_equipo_1": a1.get("dt"),  # Director técnico del equipo 1.
        "dt_equipo_2": a2.get("dt"),  # Director técnico del equipo 2.
        "formacion_equipo_1": a1.get("formacion"),  # Esquema del equipo 1.
        "formacion_equipo_2": a2.get("formacion"),  # Esquema del equipo 2.
        "alineacion_equipo_1": a1.get("alineacion"),  # Once inicial del equipo 1.
        "alineacion_equipo_2": a2.get("alineacion"),  # Once inicial del equipo 2.
    }


# Dar tipos correctos y añadir resultado y diferencia de goles.
def preparar_enfrentamientos(df):  # df sale de construir_fila.
    datos = df.copy()  # No modifica la tabla original.
    datos["fecha"] = pd.to_datetime(datos["fecha"], utc=True).dt.tz_localize(None)  # Fecha sin zona horaria.
    for columna in COLUMNAS_NUMERICAS:  # Convierte cada cantidad a número.
        datos[columna] = pd.to_numeric(datos[columna], errors="coerce")  # Texto a número, o NaN.
    datos = datos.drop_duplicates("partido_id").sort_values("fecha").reset_index(drop=True)  # Deduplica y ordena.
    datos["dif_goles"] = datos["goles_equipo_1"] - datos["goles_equipo_2"]  # Margen visto desde el equipo 1.
    datos["resultado_equipo_1"] = np.select([datos["dif_goles"] > 0, datos["dif_goles"] < 0], ["Ganó", "Perdió"], default="Empató")  # Etiqueta.
    return datos  # Tabla lista.


# Seleccionar por fechas, localía del equipo 1 o últimos N partidos.
def filtrar_enfrentamientos(df, desde=None, hasta=None, local_equipo_1=None, ultimos=None):  # Fechas inclusivas.
    datos = df.copy()  # Trabaja sobre una copia.
    if desde is not None:  # Límite inicial.
        datos = datos.loc[datos["fecha"] >= pd.Timestamp(desde).normalize()]  # Desde ese día.
    if hasta is not None:  # Límite final.
        datos = datos.loc[datos["fecha"] < pd.Timestamp(hasta).normalize() + pd.Timedelta(days=1)]  # Incluye el último día.
    if local_equipo_1 not in (None, 0, 1):  # Valida la condición.
        raise ValueError("local_equipo_1 debe ser None, 0 o 1.")  # Explica las opciones.
    if local_equipo_1 is not None:  # Filtra por localía.
        datos = datos.loc[datos["local_equipo_1"] == local_equipo_1]  # Conserva los casos pedidos.
    if ultimos is not None:  # Recorta a los más recientes.
        if not isinstance(ultimos, int) or ultimos < 1:  # Valida el recorte.
            raise ValueError("ultimos debe ser un entero positivo o None.")  # Explica el requisito.
        datos = datos.sort_values("fecha").tail(ultimos)  # Últimos N por fecha.
    if datos.empty:  # Evita resúmenes vacíos.
        raise ValueError("No hay partidos para estos filtros.")  # Informa.
    return datos.reset_index(drop=True)  # Índice consecutivo.


# Resumir el historial directo.
def resumir_enfrentamientos(df):  # Recibe la selección actual.
    n1, n2 = df["equipo_1"].iloc[0], df["equipo_2"].iloc[0]  # Nombres de los equipos.
    conteo = df["resultado_equipo_1"].value_counts().reindex(["Ganó", "Empató", "Perdió"], fill_value=0)  # Balance.
    medias = df[["goles_equipo_1", "goles_equipo_2", "corners_equipo_1", "corners_equipo_2",
                 "tiros_arco_equipo_1", "tiros_arco_equipo_2"]].mean()  # Promedios por partido.
    print(f"\n{n1} vs {n2}: {len(df)} partidos, {df['fecha'].min().date()} a {df['fecha'].max().date()}")  # Identifica la muestra.
    print(f"Balance de {n1}: {conteo['Ganó']} victorias, {conteo['Empató']} empates, {conteo['Perdió']} derrotas.")  # Muestra el balance.
    print(medias.round(2).to_string())  # Muestra los promedios.
    print("Los promedios ignoran los partidos sin dato; pocos partidos limitan cualquier conclusión.")  # Aclara límites.
    return pd.concat([conteo, medias])  # Devuelve todo en una serie.


# %% CLASE: EXTRACCIÓN DE ENFRENTAMIENTOS ENTRE DOS EQUIPOS
class ExtraccionEnfrentamientos:
    """Dado dos equipos, construye un DataFrame con sus partidos directos."""

    def __init__(self, equipo_1, equipo_2, clave_api=None, id_1=None, id_2=None):
        if equipo_1.lower() == equipo_2.lower():
            raise ValueError("Selecciona dos equipos diferentes.")
        self.equipo_1 = equipo_1
        self.equipo_2 = equipo_2
        self.clave = ''
        self.id_1 = id_1
        self.id_2 = id_2
        self.datos_completos = None
        self.datos = None
        self.resumen = None
        self._cache = {"stats": {}, "alin": {}}  # Detalles ya descargados: si algo falla, no se repiten peticiones.

    def _comprobar_datos(self):
        if self.datos is None:
            raise ValueError("Primero ejecuta cargar().")

    def buscar_equipos(self):
        """Obtiene los ids oficiales (omite la búsqueda si los pasaste al construir)."""
        if self.id_1 is None:
            self.id_1, self.equipo_1 = buscar_equipo(self.equipo_1, self.clave)
        if self.id_2 is None:
            self.id_2, self.equipo_2 = buscar_equipo(self.equipo_2, self.clave)
        return self.id_1, self.id_2

    def cargar(self, desde=None, hasta=None, ultimos=None, con_detalle=True):
        """Consulta la API. Filtrar ANTES del detalle ahorra peticiones.
        con_detalle=False omite esquinas, tiros, DT y alineaciones (solo marcadores)."""
        self.buscar_equipos()
        partidos = consultar_enfrentamientos(self.id_1, self.id_2, self.clave)
        if not partidos:
            raise ValueError("La API no devolvió enfrentamientos terminados entre estos equipos.")
        fechas = pd.to_datetime([p["fixture"]["date"] for p in partidos], utc=True).tz_localize(None)
        mascara = np.ones(len(partidos), dtype=bool)
        if desde is not None:
            mascara &= fechas >= pd.Timestamp(desde).normalize()
        if hasta is not None:
            mascara &= fechas < pd.Timestamp(hasta).normalize() + pd.Timedelta(days=1)
        partidos = [p for p, ok in zip(partidos, mascara) if ok]
        if ultimos is not None:
            partidos = partidos[-ultimos:]
        if not partidos:
            raise ValueError("No hay enfrentamientos en ese rango de fechas.")
        print(f"{len(partidos)} partidos seleccionados. Peticiones de detalle: {2 * len(partidos) if con_detalle else 0} (~{2 * len(partidos) * PAUSA_MINIMA / 60:.1f} min con la pausa actual).") if con_detalle else print(f"{len(partidos)} partidos seleccionados, sin detalle.")
        filas = []
        for i, partido in enumerate(partidos, 1):
            stats = alin = None
            if con_detalle:
                pid = partido["fixture"]["id"]
                if pid not in self._cache["stats"]:  # Solo consulta lo que falta.
                    print(f"Detalle {i}/{len(partidos)} (partido {pid}): estadísticas...")
                    self._cache["stats"][pid] = consultar_estadisticas(pid, self.clave)
                if pid not in self._cache["alin"]:
                    print(f"Detalle {i}/{len(partidos)} (partido {pid}): alineaciones...")
                    self._cache["alin"][pid] = consultar_alineaciones(pid, self.clave)
                stats, alin = self._cache["stats"][pid], self._cache["alin"][pid]
            filas.append(construir_fila(partido, self.id_1, self.id_2, stats, alin))
        self.datos_completos = preparar_enfrentamientos(pd.DataFrame(filas))
        self.datos = self.datos_completos.copy()
        self.resumen = None
        return self.datos

    def filtrar(self, desde=None, hasta=None, local_equipo_1=None, ultimos=None):
        """Siempre parte de lo ya descargado; sin argumentos restablece todo."""
        self._comprobar_datos()
        self.datos = filtrar_enfrentamientos(self.datos_completos, desde, hasta, local_equipo_1, ultimos)
        self.resumen = None
        return self.datos

    def calcular_resumen(self):
        self._comprobar_datos()
        self.resumen = resumir_enfrentamientos(self.datos)
        return self.resumen


# %% PRUEBA MANUAL
if __name__ == "__main__":
    pd.set_option("display.max_columns", None, "display.width", 250)
    extraccion = ExtraccionEnfrentamientos("Athletic Club", "Getafe")  # Toma la clave de API_FOOTBALL_KEY.
    df = extraccion.cargar(ultimos=5)  # Últimos 5 enfrentamientos, con detalle.
    print(df.drop(columns=["alineacion_equipo_1", "alineacion_equipo_2"]))  # Vista compacta.
    print(df.loc[0, "alineacion_equipo_1"])  # Ejemplo de una alineación completa.
    extraccion.calcular_resumen()
