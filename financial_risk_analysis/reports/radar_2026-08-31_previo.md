# Radar previo de swing trading — lunes 31 de agosto de 2026

**Preparado:** domingo 30-ago-2026. **Corte de mercado:** cierres del viernes 28-ago-2026. Este documento no contiene todavía precio, volumen ni vela del lunes; los niveles deberán confirmarse después de la apertura.

## Actualización del lunes a las 06:10 CDMX

La tensión entre Estados Unidos e Irán elevó Brent aproximadamente 3.4% hasta USD 91.10 y dejó los futuros de S&P 500 y Dow cerca de -0.2%. Esto añade riesgo inflacionario y de apertura defensiva. No cambia la lista de observación, pero **reduce la conveniencia de actuar durante los primeros minutos**: `S` necesita demostrar que 21.06–20.71 absorbe ventas y `GMEXICOB.MX` continúa demasiado cerca de 233–234 para comprar sin retroceso o retesteo.

SAIC ya presentó su 8-K de resultados ante la SEC a las 06:55 ET; permanece fuera del presupuesto por costo por título. No apareció una nueva confirmación técnica antes de la apertura y la decisión sigue siendo **ninguna entrada confirmada**.

## Decisión

No hay entrada confirmada. `scan_bomb_edri_confluence` no encontró ninguna confluencia en los siete activos revisados y ambos finalistas conservan una condición pendiente.

Lista Yahoo Finance de observación:

```python
["S", "GMEXICOB.MX"]
```

| Clasificación para el lunes | Activos | Lectura |
|---|---|---|
| Entrada confirmada | Ninguno | No existe confirmación de vela/volumen del lunes y el escáner BOMBA + EDRI quedó vacío. |
| Esperar confirmación | `S`, `GMEXICOB.MX` | S está cerca de EMA21 pero mantiene MACD bajo señal; GMEXICO está entre soporte y una resistencia inmediata. |
| Descartado para entrada | `NU`, `KSS`, `NIO`, `PBR`, `GAP`, `PD` | NU perdió EMA21/POC y quedó pegado a resistencia; KSS perdió medias; NIO sigue bajista antes de resultados; PBR está cerca de resistencia; GAP y PD están sobrecomprados/extendidos. |

No apareció una emisora local BMV de más de MXN 400 que superara todos los filtros.

## Dólar: rebote global, pero todavía débil frente al peso

El viernes `DX-Y.NYB` subió 0.54% y terminó sobre EMA20 y apenas sobre EMA200, pero todavía debajo de EMA50. En contraste, `USDMXN=X` cerró en 16.9635, debajo de EMA20/50/200 y con pérdida de 2.20% en 20 sesiones. La clasificación para el lunes es:

- **Corto plazo:** mixto con sesgo de fortalecimiento global del dólar.
- **Mediano plazo frente al MXN:** dólar débil mientras no recupere al menos 17.07–17.22.

La divergencia importa: no debe asumirse que el rebote de DXY elevará automáticamente USD/MXN. VIX siguió bajo y Nasdaq ganó 0.85% en cinco sesiones, pero el viernes cayó 0.52%; oro corrigió 2.85% después de estar extendido. TLT, TIP, STIP y HYG tampoco muestran una señal uniforme de refugio. Hay riesgo de otra recuperación del dólar, pero no una confirmación completa.

| Indicador | Cierre 28-ago | 1 sesión | 5 sesiones | 20 sesiones | EMA20 / EMA50 / EMA200 |
|---|---:|---:|---:|---:|---:|
| `DX-Y.NYB` | 99.70 | +0.54% | +0.91% | -0.10% | 99.56 / 99.89 / 99.66 |
| `USDMXN=X` | 16.9635 | +0.12% | +0.11% | -2.20% | 17.07 / 17.22 / 17.63 |
| `^VIX` | 14.43 | -0.55% | -4.63% | -9.76% | 15.47 / 16.34 / 17.92 |
| `BZ=F` | 89.31 | -0.43% | -5.38% | -0.90% | 89.05 / 88.24 / 84.62 |
| `STIP` | 100.64 | -0.27% | -0.28% | -0.71% | 100.90 / 101.29 / 102.27 |
| `GC=F` | 4,478.10 | -2.85% | -3.16% | +10.59% | 4,432.30 / 4,336.35 / 4,309.94 |
| `^IXIC` | 26,402.42 | -0.52% | +0.85% | +4.05% | 26,224.50 / 25,993.23 / 24,459.25 |
| `TLT` | 82.88 | -0.30% | +1.01% | +0.77% | 82.79 / 83.54 / 85.76 |
| `TIP` | 106.94 | -0.47% | -0.18% | -0.64% | 107.31 / 107.90 / 109.40 |
| `^IBEX` | 20,041.90 | +0.81% | +0.40% | +1.31% | 19,950.26 / 19,620.51 / 18,100.14 |
| `^MXX` | 65,484.32 | -0.53% | -0.37% | -2.17% | 65,675.93 / 66,276.80 / 65,826.86 |
| `HYG` | 79.74 | -0.16% | +0.16% | +0.33% | 79.68 / 79.68 / 79.94 |

El lunes no tiene un dato macroeconómico estadounidense de primer nivel programado; el riesgo de calendario aumenta el martes con PMI/ISM, JOLTS y el reporte de NIO.

## Activos conservados

Conversión SIC: `USDMXN=X` = 16.9635. Los costos no incluyen comisión, spread ni deslizamiento.

| Yahoo | Mercado | Cierre | Costo estimado MXN | Acciones con MXN 500 | Soporte | Resistencia | Invalidación | Riesgo principal |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `S` | SIC, estatus activo | USD 21.54, 28-ago 16:00 ET | 365.39 | 1 | 21.06 / 20.71; -2.23% / -3.85% | 22.25 / 22.71; +3.30% / +5.43% | Cierre <20.70 | Hueco posterior al reporte, MACD bajo señal, ADX débil y posible baja liquidez local SIC. |
| `GMEXICOB.MX` | BMV, serie B activa | MXN 229.19, cierre 28-ago | 229.19 | 2 | 224.51–223.03; -2.04% a -2.69% | 233.03–234.00; +1.68% a +2.10% | Cierre <222.40 | Está más cerca de resistencia que de soporte; RVOL 0.69 y exposición a dólar/metales. |

### `S`: qué tendría que ocurrir

- Estructura: precio 21.54 > EMA50 19.68 > EMA89 18.41 > EMA200 17.27; las pendientes siguen positivas.
- Indicadores de `reporte_tecnico_completo`: RSI 46.83; estocástico %K 73.76 > %D 30.58; MACD 0.581 < señal 0.761; ADX 15.70; ATR 1.17; RVOL 2.13.
- POC de 180 sesiones: 14.69, demasiado alejado para ser soporte operativo inmediato.
- **Confirmación válida:** rechazo alcista de 21.06–20.71 y recuperación de 21.80–22.00 con volumen. Si abre sobre 22.25, no perseguir: esperar retesteo de esa zona.
- Catalizador: revisiones de analistas después de que ingresos y ARR crecieran, frente a una guía de beneficio que decepcionó.

### `GMEXICOB.MX`: qué tendría que ocurrir

- Cierre del viernes incorporado manualmente desde BMV/segunda fuente: 229.19; EMA21/50/89/200 actualizadas a 223.03 / 215.30 / 209.56 / 193.25.
- Indicadores replicando las fórmulas del notebook: RSI 54.04; estocástico %K 41.78 < %D 56.60; MACD 6.08 > señal 5.41; ADX 13.70; ATR 6.88; RVOL 0.69.
- POC aproximado: 208.43, debajo de las medias y sin utilidad como entrada inmediata.
- **Confirmación válida:** preferir retroceso y rechazo de 224.5–223.0. Un rompimiento de 233–234 no es entrada hasta que exista retesteo; comprar directamente ahí significaría comprar resistencia.
- Catalizador/riesgo: exposición a cobre y metales; el rebote de DXY y la corrección del oro pueden añadir volatilidad.

## Descartes que conviene conservar en pantalla

- `NU`: cerró USD 14.30 (-3.90%), debajo de EMA21 14.46 y POC 14.41; está sólo 0.56% debajo de la primera resistencia 14.38. EMA200 14.26 es soporte estructural, pero no hay rechazo confirmado. Reconsiderar únicamente tras recuperar 14.46 y retestearla.
- `KSS`: USD 17.50, debajo de EMA21 18.33 y EMA50 17.90; MACD -0.131 < señal 0.070. La zona 18.04 rota no vuelve a ser soporte sin retesteo.
- `NIO`: USD 4.37; precio debajo de EMA21/50/89/200 4.55 / 4.78 / 5.01 / 5.21. El reporte del martes aumenta el riesgo de hueco.
- `GAP` y `PD`: volumen alto, pero RSI 71.0 y 75.5 respectivamente; están extendidos y no son entradas de soporte.

## Reportes próximos

### Lunes 31-ago: SAIC — confirmado, pero fuera de presupuesto

SAIC confirmó Q2 fiscal 2027 antes de la apertura y llamada a las 10:00 ET. El cierre de USD 125.96 equivale aproximadamente a MXN 2,137, por lo que no cabe en el capital de referencia ni se agrega a la lista.

### Martes 1-sep: NIO — confirmado antes de apertura

NIO confirmó resultados Q2 2026 y llamada a las 08:00 ET. Es asequible —USD 4.37 ≈ MXN 74.13— y continúa activo en el SIC, pero queda descartado técnicamente antes del evento.

Último trimestre disponible, Q1 2026 frente a Q1 2025:

| Métrica | Q1 2026 | Comparación interanual |
|---|---:|---:|
| Ingresos | RMB 25,532.7m | +112.2% |
| Margen de vehículos | 18.8% | 10.2% en Q1 2025 |
| EBIT / margen EBIT | -RMB 308.8m / -1.21% | Pérdida operativa mejoró aproximadamente 95.2% |
| Utilidad neta / margen neto | -RMB 332.1m / -1.30% | -RMB 6,750m un año antes |
| Efectivo e inversiones disponibles | RMB 48.2bn | N/D homogéneo en el comunicado comparativo |
| Razón corriente, prueba ácida, ROE, ROA, endeudamiento, apalancamiento, solvencia y cobertura | N/D | El comunicado no proporciona bases suficientes para estos cálculos completos |
| EBITDA, deuda neta/EBITDA, CFO y FCF | N/D | No deben inferirse con datos incompletos |
| P/E | N/M | Pérdida neta |
| EV/EBITDA, P/B y FCF yield | N/D | Falta actualización homogénea de mercado y flujos |

Reacción relativa frente a `DRIV` en sus cuatro reportes anteriores:

| Reporte | Día 0 | 1 sesión | 5 sesiones | RVOL día 0 |
|---|---:|---:|---:|---:|
| Q2 2025 | +4.84 pp | +1.09 pp | -2.32 pp | 1.04 |
| Q3 2025 | -5.34 pp | -7.50 pp | -22.07 pp | 1.70 |
| Q4 2025 | +14.41 pp | +9.10 pp | +20.33 pp | 4.06 |
| Q1 2026 | -1.94 pp | -11.49 pp | -7.42 pp | 3.22 |

El historial muestra reacciones extremas y no direccionales; no se anticipa el evento con una compra.

### Seguimiento: SentinelOne

El reporte publicado el jueves mostró ingresos de USD 291.98m (+20.6% interanual) y ARR de USD 1.218bn (+22%). Margen operativo GAAP -31.1%, margen no GAAP 10%, pérdida neta USD 93.4m y margen neto -32%. Razón corriente 1.45, prueba ácida aproximada 1.27, pasivos/activos 39.2%, activos/pasivos 2.55 y apalancamiento activos/patrimonio 1.64. CFO de seis meses USD 31.95m y FCF simple aproximado USD 17.48m. P/E y deuda neta/EBITDA no son significativos; P/B aproximado 5.3.

La acción cayó 5.15% el viernes frente a -0.52% del Nasdaq: reacción relativa de aproximadamente -4.63 puntos porcentuales. Las reacciones a una y cinco sesiones todavía no existen.

## Fuentes

- [Yahoo Finance: series utilizadas por el barrido](https://finance.yahoo.com/)
- [BMV: GMEXICO B activa e información financiera](https://www.bmv.com.mx/es/Grupo_BMV/InfoFinanciera/GMEXICO-6008)
- [BMV: SentinelOne activo en el SIC](https://www.bmv.com.mx/es/emisoras/perfil/S1-36936)
- [BMV: NIO activo en el SIC](https://www.bmv.com.mx/es/emisoras/perfil/NIO-34543)
- [NIO RI: fecha y hora oficial del reporte Q2 2026](https://ir.nio.com/)
- [NIO: resultados oficiales Q1 2026](https://ir.nio.com/static-files/254713bf-8d86-4da7-be26-5ddc42281ba5)
- [SAIC RI: llamada y reporte del 31-ago](https://investors.saic.com/news-events/events)
- [SentinelOne RI: resultados Q2 fiscal 2027](https://investors.sentinelone.com/press-releases/news-details/2026/SentinelOne-Announces-Second-Quarter-Fiscal-Year-2027-Financial-Results/default.aspx)
- [Histórico de S del 28-ago](https://ca.investing.com/equities/sentinelone-historical-data)
- [Histórico de NU del 28-ago](https://www.financecharts.com/stocks/NU/summary/price)
- [Histórico de GMEXICO B del 28-ago](https://www.investing.com/equities/gmexico-historical-data)
- [Calendario económico de BLS 2026](https://www.bls.gov/schedule/2026/home.htm)
- [Calendario semanal de resultados; fechas agregadas deben tratarse como tentativas](https://www.kiplinger.com/investing/stocks/17494/next-week-earnings-calendar-stocks)
- [AP: tensión geopolítica, petróleo y futuros del 31-ago](https://apnews.com/article/645e30123c3a0633a306466af71c3fa1)
- [SEC: 8-K de resultados de SAIC presentado el 31-ago](https://www.sec.gov/Archives/edgar/data/1571123/000157112326000131/0001571123-26-000131-index.htm)

Este radar es investigación, no una orden automática. En SIC debe revisarse el libro local y usarse orden limitada: el volumen del NYSE/Nasdaq no representa la liquidez disponible en México.
