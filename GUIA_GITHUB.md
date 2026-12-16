# Cómo lanzar el Modelo NFL como tu propia página (y app)

Con esto el modelo se actualiza solo y queda publicado en una dirección tuya, por ejemplo
`https://TU-USUARIO.github.io/modelo-nfl/`. Todo es gratis salvo el plan de The Odds API que ya usas.

## 1. Crear la cuenta y el repositorio (una sola vez)
1. Crea una cuenta en https://github.com (gratis).
2. Arriba a la derecha: **+ → New repository**.
   - Nombre: `modelo-nfl`
   - Visibilidad: **Public**. Con el plan gratuito, GitHub Pages solo publica repositorios públicos (ver la nota al final).
   - Crear.
3. Descomprime `nfl_modelo.zip` en tu computadora.
4. En la página del repositorio: **Add file → Upload files**, arrastra **todo el contenido** de la carpeta
   `nfl_modelo` (no la carpeta en sí: deben quedar `generar_pagina.py`, `nflmodel/`, `data/`, `web/`, etc. en la raíz)
   y presiona **Commit changes**.
   - La carpeta `.github` a veces no se ve en el explorador porque empieza con punto. Si no se subió, crea el archivo
     a mano: **Add file → Create new file**, nombre `.github/workflows/actualizar.yml` y pega el contenido del archivo del zip.

## 2. Guardar tu clave de The Odds API (secreta)
1. En el repositorio: **Settings → Secrets and variables → Actions → New repository secret**.
2. Name: `ODDS_API_KEY` · Secret: tu clave.
3. La clave nunca queda en el código ni en la página publicada.

## 3. Activar la página
1. **Settings → Pages**.
2. En **Source** elige **GitHub Actions**.

## 4. Primera actualización
1. Pestaña **Actions** → si pide habilitar los workflows, acéptalo.
2. Elige **Actualizar modelo NFL → Run workflow**.
3. Tarda unos 10–20 minutos. Al terminar, la dirección de tu página aparece en el paso "deploy".

Desde ahí se actualiza sola:
- **Martes 9:00 a.m.** (resultados y nueva semana)
- **Jueves 4:00 p.m.** (antes del partido del jueves)
- **Sábado 3:00 p.m.** (reporte final de lesiones y momios)

Y cuando quieras: **Actions → Actualizar modelo NFL → Run workflow**.
Cada actualización gasta ~17 créditos de The Odds API (3 de momios + 1 por partido para totales por equipo de FanDuel).

## 5. Ajustes que hacías conmigo (se editan en GitHub, desde el navegador o el celular)
Abre el archivo, toca el lápiz (✏️), cambia y **Commit changes**. Aplica en la siguiente actualización.

- `config/qb_override.json` — forzar el QB titular cuando nflverse aún no lo refleja.
  ```json
  { "NE": ["00-0038476", "Tommy DeVito"] }
  ```
  El ID (gsis_id) del jugador está en `data/players.csv`. Borra la línea cuando ya no haga falta.
- `config/bajas_manual.json` — jugadores que sabes que no juegan y el reporte aún no lo dice, y "rol nuevo".
  ```json
  { "2026_15": [["00-0038134", "Kenneth Walker III"]],
    "rol_nuevo": { "2026_15": [["00-0041561", "Nombre", "nuevo titular"]] } }
  ```
- `config/pagina.json` — `"logos": true` muestra los logos; `false` muestra abreviaturas con colores.
- **Cambio de temporada:** en `.github/workflows/actualizar.yml` cambia `TEMPORADA: "2026"` por el año nuevo.

## 6. Usarla como app en el celular
- **iPhone:** abre tu página en Safari → botón Compartir → **Agregar a pantalla de inicio**.
- **Android:** ábrela en Chrome → menú ⋮ → **Agregar a la pantalla principal** (o "Instalar app").

## 7. Pasar tus apuestas registradas
Tus apuestas de la página de Claude viven en tu cuenta de Claude; tu página nueva las guarda en el navegador.
Para pasarlas: en la página de Claude, sección **Mis apuestas → Copiar respaldo**; en tu página nueva → **Pegar respaldo**.
Haz lo mismo para pasarlas entre dispositivos (computadora ↔ celular).

## Si algo falla
- En **Actions** verás el paso en rojo y el mensaje de error. Lo más común:
  - *nflverse no respondió*: vuelve a correrlo más tarde (Run workflow).
  - *Clave inválida o sin créditos*: revisa el secret `ODDS_API_KEY` o tu plan.
- Puedes mandarme el mensaje de error o el zip del repositorio y lo arreglo.

## Nota sobre privacidad
- Con el plan gratuito el repositorio debe ser **público** para usar GitHub Pages: cualquiera podría ver el código y los datos
  (no tus apuestas, que viven en tu navegador, ni tu clave, que está protegida en Secrets).
- Si prefieres todo privado: repositorio **Private** + GitHub Pro (4 USD/mes), o publicar con Netlify o Cloudflare Pages.
- La dirección de la página no aparece en buscadores mientras no la compartas, pero no tiene contraseña.

Los logos de los equipos son marcas registradas de la NFL y sus equipos; la página solo los enlaza desde los datos
públicos de nflverse. Para uso personal no hay problema, pero si algún día la ofreces al público o cobras por ella,
conviene quitarlos (`"logos": false`).
