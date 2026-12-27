"""Candado: abre la página recién generada en un navegador y comprueba que el registro diga lo mismo.

Si un solo pick (equipo, línea u over/under) no coincide, termina con error y la actualización no se publica.
Uso: python verificar_registro.py [web/modelo_nfl.html]
"""
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time

f = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "web/modelo_nfl.html")
chrome = next((c for c in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser") if shutil.which(c)), None)
if not chrome:
    sys.exit("No hay navegador para verificar el registro")
dom = subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--virtual-time-budget=5000", "--dump-dom",
                      f"file://{f}#verificar"], capture_output=True, text=True, timeout=120).stdout
m = re.search(r'<pre id="verif">([^<]+)</pre>', dom)
if not m:
    sys.exit("La página no respondió a la verificación")
v = json.loads(base64.b64decode(m.group(1)))
h = open(f, encoding="utf-8").read()
D = json.JSONDecoder().raw_decode(h[h.index("const DATA =") + 12:].lstrip())[0]
reg, ahora, n, mal = {r["id"]: r for r in D["registro"]}, time.time() * 1000, 0, []
for p in v["picks"]:
    if p["inicio"] <= ahora:
        continue      # ya empezó: el registro quedó congelado con la última versión de antes
    r = reg.get(p["id"])
    if not r or not r.get("exacto"):
        mal.append(f"{p['id']}: no está en el registro")
        continue
    for k in ("ml", "sp", "tot"):
        if bool(p.get(k)) != bool(r.get(k)):
            mal.append(f"{p['id']} {k}: falta en uno de los dos")
        elif p.get(k):
            n += 1
            if p[k]["pick"] != r[k]["pick"] or abs((p[k].get("linea") or 0) - (r[k].get("linea") or 0)) > 1e-6 or abs(p[k]["p"] - r[k]["p"]) > 0.005:
                mal.append(f"{p['id']} {k}: página {p[k]} / registro {r[k]['pick']} {r[k].get('linea')} {r[k]['p']}")
    # señales recién registradas: mismo lado, misma línea y 2+ puntos en la página
    for x in r.get("senal", []):
        if x["ts"] != r["registrado"]:
            continue
        n += 1
        d = p["m"] - p["sl"] if x["mercado"] == "spread" else p["t"] - p["tl"]
        lado = (r["local"] if d > 0 else r["visita"]) if x["mercado"] == "spread" else ("Over" if d > 0 else "Under")
        linea = (-p["sl"] if d > 0 else p["sl"]) if x["mercado"] == "spread" else p["tl"]
        if lado != x["pick"] or abs(linea - x["linea"]) > 1e-6 or abs(abs(d) - x["dif"]) > 0.02:
            mal.append(f"{p['id']} señal {x['mercado']}: página {lado} {linea} / registro {x['pick']} {x['linea']}")
if mal:
    sys.exit("EL REGISTRO NO COINCIDE CON LA PÁGINA:\n" + "\n".join(mal))
print(f"Registro verificado: {n} de {n} picks coinciden con la página ({v['casa']})")
