# Modelo predictivo NFL: ganador, spread, over/under y totales por equipo

Modelo en Python entrenado con datos públicos de **nflverse** (resultados y líneas de cierre desde 1999, y play-by-play con EPA desde 2006). Para cada partido da:

- **Ganador**: probabilidad de victoria y el momio "justo" (sin comisión).
- **Spread**: margen proyectado y probabilidad de cubrir (incluida la de push en líneas enteras).
- **Over/Under del partido**: total proyectado y P(over).
- **Over/Under por equipo**: puntos proyectados de cada equipo y P(over) contra su total.
- **Apuestas con valor**: valor esperado (EV) con los momios reales y tamaño sugerido (1/4 de Kelly, con tope del 3% del bankroll).

## Instalación

```bash
pip install -r requirements.txt
```

El paquete ya trae `data/games.csv` y `data/team_epa.csv`, el EPA por partido de 2006 a la semana 9 de 2026. No hay que descargar nada más para empezar.

## Uso semanal

```bash
python predict.py --actualizar            # baja resultados y líneas nuevas y predice la próxima semana
python predict.py --temporada 2026 --semana 10
python predict.py --lineas mis_lineas.csv --bankroll 2000 --min-ev 0.04
```

`--actualizar` descarga `games.csv` (con líneas actualizadas) y el play-by-play de la temporada en curso (unos 10–20 MB). Los resultados se guardan en `salidas/`.

**Usa las líneas de TU casa de apuestas** con `--lineas`. El CSV necesita la columna `game_id` (por ejemplo `2026_10_KC_ATL`) y cualquiera de estas: `spread_line` (positivo = el local es favorito), `total_line`, `home_moneyline`, `away_moneyline`, `home_spread_odds`, `away_spread_odds`, `over_odds`, `under_odds`, `home_tt_line`, `away_tt_line`, `home_tt_over_odds`, `home_tt_under_odds`, `away_tt_over_odds` y `away_tt_under_odds`. Si no das un total por equipo, se usa el implícito: (total ± spread) / 2.

## Momios por casa (FanDuel, BetMGM, DraftKings, Pinnacle y más)

1. Crea `config/odds_api.json` con tu clave de The Odds API, copiando `config/odds_api.example.json`. **Nunca lo compartas ni lo subas a internet.**
2. `generar_pagina.py` descarga los momios de 10 casas en cada corrida (3 créditos; el plan gratis da 500 al mes). Usa `--sin-momios` para no gastar créditos.
3. En la página:
   - eliges tu casa (FanDuel por defecto), y sus líneas se cargan en cada partido;
   - el **comparador** muestra todas las casas con el EV según el modelo y resalta la mejor opción de cada lado;
   - "Apuestas con valor" indica **en qué casa** conviene cada apuesta.
4. **Referencia: Pinnacle.** El modelo se ancla en su precio justo: la línea corregida por la comisión. Si una casa paga más que ese precio justo, ahí hay valor aunque el modelo no difiera.
5. bet365 no está disponible para la NFL en este servicio.

## Página web

```bash
python generar_pagina.py        # crea web/modelo_nfl.html con las próximas 2 semanas
```

Es un solo archivo HTML. Ábrelo con doble clic, no necesita servidor. Incluye:
- **Proyecciones y mercados** de cada partido. Puedes escribir las líneas y momios de tu casa, y recalcula al instante las probabilidades, el EV y el monto a apostar con la misma matemática del modelo.
- **Datos clave** de cada partido: récord, ATS, over/under, puntos por partido, rankings de EPA (ataque, defensa, pase, carrera), QB, descanso, últimos 3, enfrentamientos recientes y notas automáticas (cambio de QB, bye, ventajas de matchup, tendencias).
- **Props de jugadores**: QB (yardas de pase, completos, intentos, TD, intercepciones, yardas por tierra si corre), RB (yardas, acarreos, recepciones, yardas por recepción, anota TD) y WR/TE (recepciones, yardas, anota TD). Escribes la línea y los momios de tu casa y ves P(over/under) y EV. Incluye los últimos 5 partidos y el estado en el reporte de lesiones.
- **Mis apuestas**: registro con línea de cierre, CLV (EV medido contra el cierre), resultado, ganancia y ROI. Abierto como archivo local se guarda en el navegador; en la página publicada en Claude, en tu cuenta.
- **Registro del modelo**: lo que predijo en ganador, spread y total en cada partido, si acertó, la línea al predecir contra la de cierre (CLV), y el resultado de las marcadas con valor.
  - Se guarda en `data/registro.json`; no borres ese archivo.
  - Cuenta la **primera** predicción hecha cuando ambos equipos ya jugaron su partido anterior. Antes de eso es "preliminar" y se reemplaza; después solo se reemplaza si cambia el QB titular.
  - Las semanas previas al registro se reconstruyen con un modelo entrenado solo con temporadas anteriores, contra la línea de cierre.
  - **CLV** = puntos de probabilidad ganados contra el cierre: 0 si la línea no se movió, positivo si conseguiste mejor número.
- **Movimiento de líneas** en cada partido: cada vez que corres `generar_pagina.py` se guarda una foto de las líneas (solo si cambiaron) en `data/lineas_historial.csv`, y al jugarse se agrega el cierre. Entre más seguido actualices (por ejemplo lunes, miércoles y viernes), más completa sale la gráfica.
- **Ranking de equipos** con QB, y el **backtest**.

## Props de jugadores (`nflmodel/props.py`)

- **Datos:** estadísticas por jugador y partido de nflverse desde 2018 (`data/jugadores.csv`) y reporte de lesiones (`data/lesiones.csv`). `predict.py --actualizar` refresca los dos.
- **Quién aparece:** el QB titular, los 2 RB y los 4 WR/TE con más uso en los últimos 3 partidos del equipo. Los jugadores *Out* se excluyen y los que tienen *Duda* o *Improbable* se marcan.
- **Variables:**
  - promedios exponenciales del jugador (cortos y largos) y su porcentaje de targets y acarreos,
  - **% de snaps ofensivos** y **uso en zona roja** (dentro de la yarda 20),
  - volumen reciente del equipo y **PROE** (cuánto pasa más o menos de lo esperado),
  - **targets y acarreos que liberan compañeros ausentes** (Out/Doubtful en el reporte),
  - lo que la defensa rival permite a esa posición,
  - el total implícito del equipo y el spread del mercado.
- **Modelo:** un gradient boosting por cada prop (pérdida Poisson en conteos, cuadrática en yardas, clasificador para "anota TD").
- **Distribución:** resultados reales, fuera de muestra, de jugadores con proyección parecida, escalados a la proyección. Encima va una calibración Platt ajustada con varias líneas (30%-125% de la proyección) y solo con jugadores que tienen línea real. En pase y recepción, la proyección baja si el pronóstico trae lluvia o viento.
- **Validación walk-forward 2022-2025:**
  - En QB mejora claramente al promedio reciente (yardas de pase −8% de error, completos −9%, intentos −10%).
  - En RB y WR/TE mejora poco en yardas y recepciones (+1–2%) y más en "anota TD" (−7% a −10% Brier).
  - Referencia de techo: un "oráculo" que conociera de antemano el promedio de toda la temporada del jugador apenas mejora 8–9% al promedio reciente en yardas de RB/WR. La mayor parte del error es azar.
  - No hay histórico público de líneas de props, así que no hay ROI de backtest: contra las casas reales la ventaja debe ser menor.

## Backtest

```bash
python backtest.py                         # 2012-2025, walk-forward
python backtest.py --modo modelo           # proyección pura, sin anclar al mercado
python backtest.py --peso-spread 0.3 --peso-total 0.2
```

Cada temporada se predice con un modelo entrenado solo con las temporadas anteriores. Los ratings de cada semana usan solo partidos previos, así que no hay fuga de información.

## Cómo funciona

1. **Ratings ajustados por rival** (`features.py`). Cada semana se ajusta una regresión ridge con pesos que decaen con el tiempo (vida media de unas 10 semanas, con regresión a la media en la pretemporada): `stat = media + ofensiva[equipo] + defensiva[rival] + local`. Se aplica a puntos, EPA/jugada, tasa de éxito, EPA de pase y EPA de carrera. El *garbage time* queda fuera (prob. de victoria <10% o >90%).
2. **QB titular**: rating individual con EPA por dropback (pases, sacks y scrambles), con más peso en lo reciente (vida media ~1.5 temporadas) y encogido hacia nivel de reemplazo (−0.10) con un prior de 250 dropbacks. Entran al modelo su rating, el del QB rival y la diferencia contra el titular del partido anterior.
3. **Contexto**: descanso y diferencia de descanso, semana bye, partido corto, domo, viento, frío, partido divisional, playoffs y cambio de QB titular.
4. **Puntos por equipo** (`model.py`): ridge sobre esas variables. Spread = puntos local − puntos visita; total = suma.
5. **De la proyección a probabilidades**: distribución discreta, normal × multiplicadores empíricos por valor. Los multiplicadores capturan los números clave: un margen de 3 sale unas 2.6 veces más seguido de lo que predice una normal y uno de 7 unas 1.8 veces. Lo mismo pasa con 17, 20 y 24 en los puntos de un equipo. Las probabilidades de push salen solas.
6. **Modo `mercado`** (el de por defecto): proyección final = línea + peso × (modelo − línea), con pesos de 0.15 para el spread y 0.10 para los totales. El moneyline parte del precio sin comisión. En **modo `modelo`** se usa solo la proyección propia.

## Resultados del backtest (2012-2025, 3,829 partidos, contra líneas de CIERRE, con ajuste por QB)

| Métrica | Modelo | Sin QB | Mercado (cierre) |
|---|---|---|---|
| Acierto del ganador | 66.5% | 66.4% | 66.4% |
| Brier del ganador | 0.2111 | 0.2114 | 0.2109 |
| MAE del margen (proyección pura) | 10.15 | 10.24 | 9.97 |
| MAE del total (proyección pura) | 10.66 | 10.73 | 10.51 |

Apuestas con EV ≥ 3% en modo mercado (1 unidad cada una):

| Mercado | n | % ganadas | ROI |
|---|---|---|---|
| Spread | 614 | 53.1% | +7.9% |
| Over/Under | 130 | 50.8% | +3.6% |
| Moneyline | 443 | 34.0% | +0.8% |
| Total por equipo* | 26 | 52.0% | −0.7% |
| **Todas** | 1,213 | | **+4.7%** |

\* Usa la línea implícita a −110 porque no hay histórico de totales por equipo.

**Lectura honesta:**
- Con el rating de QB, el modelo ya aporta información que la línea de cierre no tiene: al combinarlos, su coeficiente es 0.19 con t = 2.1 (sin QB era ~0.1 y no significativo).
- Fueron 8 temporadas positivas de 14, pero **2022-2025 salieron negativas** (−19% por apuesta). El mercado se ha vuelto más eficiente, así que no des por hecho que la ventaja histórica sigue.
- El uso más realista: comparar contra **líneas tempranas** o de varias casas, y medir tu **CLV** en la sección "Mis apuestas" de la página.

## Ideas para mejorarlo

- Lesiones del reporte semanal y líneas de apertura para backtestear contra ellas.
- Viajes y zona horaria, árbitros y clima pronosticado en lugar del registrado.
- Calibrar los pesos de mezcla por mercado con validación anidada.

## Estructura

```
nflmodel/data.py      carga de games.csv y agregados de play-by-play
nflmodel/features.py  ratings secuenciales y variables de contexto
nflmodel/model.py     regresión de puntos, distribuciones y modos mercado/modelo
nflmodel/betting.py   momios, EV, Kelly
backtest.py           evaluación walk-forward
predict.py            predicciones de la semana
generar_pagina.py     página web interactiva (web/plantilla.html -> web/modelo_nfl.html)
descargar_datos.py    reconstruye todo el histórico de EPA desde cero (~370 MB)
```

Apuesta solo lo que puedas perder. Ningún modelo garantiza ganancias.

## Polymarket y partidos empezados (26-dic-2026)
- `nflmodel/polymarket.py`: probabilidad de ganar y precio de los últimos 7 días (público, sin clave). Solo informativo.
- `momios.py` ignora los partidos que ya empezaron: la API manda momios en vivo. Se conservan los últimos de antes del inicio.
- La página marca "En juego" / "Ya jugado" y saca esos partidos de las apuestas con valor.

## Registro de resultados (26-dic-2026)
- El registro guarda lo que MOSTRÓ la página en su última versión antes del inicio (`nflmodel/pagina.py` hace el mismo cálculo que `compute()` en la plantilla).
- `verificar_registro.py` abre la página en un navegador y compara pick por pick. Si algo no coincide, la Action falla y no se publica.
- Solo los partidos con `exacto: true` cuentan en los récords; los demás son aproximados y se muestran aparte.

## Señales tempranas y ratings de mercado (26-dic-2026)
- Motor: `market_ratings()` en `nflmodel/features.py` agrega `mk_c` y `mk_l` (valoración del mercado en semanas anteriores, sin usar la línea del propio partido).
- Señal: la proyección difiere 2+ puntos (`DIF_SENAL`) de la línea en una versión publicada a más tardar el martes anterior al partido, con los dos equipos sin partidos pendientes. Se guarda una vez en `registro.json` (`senal`) y no se modifica.
- La regla anterior (EV >= 3%) se retiró; sus resultados hasta la semana 16 se conservan en `valor`.
- Lunes: `solo_lineas=true` en la Action baja solo ganador, spread y total (3 créditos).

## Titulares lesionados (26-dic-2026)
- `nflmodel/lesiones.py`: cada titular Out (o Doubtful, x0.8) del reporte de la semana resta 0.64 puntos por su % de jugadas; se reparte entre los dos equipos y el total no cambia. `aj` y `bajas` van en cada partido.
- `data/uso_titulares.csv`: últimas 6 apariciones de cada jugador; la Action lo actualiza.
- Las señales tempranas usan la proyección sin este ajuste.

## Props contra líneas reales (desde el 27-dic-2026)
- `python bajar_props.py SF_KC` baja 6 mercados de un partido (6 créditos), SOLO cuando el usuario lo pide. Guarda todas las casas en `data/props_lineas.csv` con la proyección y la probabilidad del modelo, y FanDuel en `data/semillas/` para la página.
- Sin monto sugerido hasta medir resultados. `config/bajas_manual.json` ("rol_nuevo") marca proyecciones no confiables.

## Props: uso según quién juega (27-dic-2026)
- `nflmodel/roles.py` agrega a RB y WR/TE la participación repartida solo entre los que juegan hoy, la competencia activa, el último partido y el uso en partidos con el mismo líder o sin los que faltan. `activos_hoy()` y `ausentes()` en `props.py` deciden quién juega.
- Los que no juegan ya no ocupan lugar en la lista: se proyecta al suplente.
