import os
import json
import math
from datetime import datetime, timezone, timedelta

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import numpy as np
import xarray as xr
from PIL import Image
from scipy import ndimage

# =========================
# CONFIGURACIÓN PRINCIPAL
# =========================
BUCKET = "noaa-goes19"
PREFIX_BASE = "ABI-L2-CMIPF"

# Recorte aproximado Provincia de Buenos Aires + entorno inmediato
LAT_MIN, LAT_MAX = -41.5, -33.0
LON_MIN, LON_MAX = -63.8, -56.2

# Umbral de temperatura de tope nuboso para detectar núcleos (°C)
UMBRAL_C = -50.0
MIN_PIXELES_CELDA = 12

# Parámetros de seguimiento (tracking)
DIFF_MIN_MINUTOS = 5.0
DIFF_MAX_MINUTOS = 90.0
VEL_MIN_KMH = 5.0     # debajo de esto no se dibuja flecha (estacionaria)
VEL_MAX_KMH = 110.0   # tope físico para descartar emparejamientos falsos

# Rutas de salida
OUT_DIR = os.path.join("web", "data")
IMG_PATH = os.path.join(OUT_DIR, "ultima_ir.png")
JSON_PATH = os.path.join(OUT_DIR, "celdas_actuales.json")
ESTADO_PATH = "estado_anterior.json"

os.makedirs(OUT_DIR, exist_ok=True)


# =========================
# UTILIDADES GEOGRÁFICAS
# =========================
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def calcular_rumbo(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    brng = (math.degrees(math.atan2(y, x)) + 360) % 360
    rumbos = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
    idx = int((brng + 22.5) // 45) % 8
    return brng, rumbos[idx]


# =========================
# DESCARGA ÚLTIMO GOES-19
# =========================
def descargar_ultimo_c13():
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    ahora_utc = datetime.now(timezone.utc)

    # Busca en la hora actual y hasta 2 horas atrás por si recién cambia la hora
    for delta_h in range(3):
        t = ahora_utc - timedelta(hours=delta_h)
        doy = t.strftime("%j")
        prefix = f"{PREFIX_BASE}/{t.year}/{doy}/{t.hour:02d}/"
        resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
        if "Contents" not in resp:
            continue

        # Filtra únicamente Banda 13 (Clean IR Longwave Window)
        c13_files = [
            obj for obj in resp["Contents"]
            if "M6C13_" in obj["Key"] and obj["Key"].endswith(".nc")
        ]
        if c13_files:
            c13_files.sort(key=lambda x: x["Key"])
            key = c13_files[-1]["Key"]
            local_nc = "ultimo_goes19_c13.nc"
            print(f"Descargando: {key}")
            s3.download_file(BUCKET, key, local_nc)
            return local_nc, key

    raise RuntimeError("No se encontraron archivos GOES-19 Canal 13 en las últimas 3 horas.")


def extraer_timestamp_utc(key):
    # Ej: ..._s20263641350205_...
    parte_s = [p for p in key.split("_") if p.startswith("s") and len(p) >= 14][0]
    anio = int(parte_s[1:5])
    doy = int(parte_s[5:8])
    hh = int(parte_s[8:10])
    mm = int(parte_s[10:12])
    ss = int(parte_s[12:14])
    return datetime(anio, 1, 1, hh, mm, ss, tzinfo=timezone.utc) + timedelta(days=doy - 1)


# =========================
# CONVERSIÓN PROYECCIÓN ABI -> LAT/LON
# =========================
def calcular_lat_lon(ds):
    proj = ds["goes_imager_projection"]
    sat_h = float(proj.perspective_point_height)
    sat_lon = float(proj.longitude_of_projection_origin)
    r_eq = float(proj.semi_major_axis)
    r_pol = float(proj.semi_minor_axis)
    H = sat_h + r_eq

    x = ds["x"].values
    y = ds["y"].values
    xx, yy = np.meshgrid(x, y)

    sin_x = np.sin(xx)
    cos_x = np.cos(xx)
    sin_y = np.sin(yy)
    cos_y = np.cos(yy)

    a = sin_x ** 2 + (cos_x ** 2) * (cos_y ** 2 + (r_eq / r_pol) ** 2 * sin_y ** 2)
    b = -2 * H * cos_x * cos_y
    c = H ** 2 - r_eq ** 2

    disc = b ** 2 - 4 * a * c
    rs = np.full_like(disc, np.nan, dtype=np.float64)
    valido = disc >= 0
    rs[valido] = (-b[valido] - np.sqrt(disc[valido])) / (2 * a[valido])

    sx = rs * cos_x * cos_y
    sy = -rs * sin_x
    sz = rs * cos_x * sin_y

    lat = np.degrees(np.arctan((r_eq / r_pol) ** 2 * (sz / np.sqrt((H - sx) ** 2 + sy ** 2))))
    lon = sat_lon - np.degrees(np.arctan(sy / (H - sx)))
    return lat, lon


# =========================
# PALETA DE COLOR IR (°C)
# =========================
def colorizar_ir(temp_c):
    """Genera imagen RGBA transparente: muestra nubes frías <= -30°C."""
    h, w = temp_c.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # Puntos de control (temp °C -> R, G, B, A)
    stops = [
        (-80.0, (255, 0, 255, 240)),    # magenta muy frío
        (-65.0, (255, 60, 0, 235)),     # rojo/naranja intenso
        (-52.0, (255, 210, 0, 225)),    # amarillo
        (-42.0, (0, 200, 160, 200)),    # verde agua
        (-30.0, (20, 120, 255, 160)),   # azul translúcido
    ]

    mask = np.isfinite(temp_c) & (temp_c <= -30.0)
    t_vals = temp_c[mask]

    r = np.zeros_like(t_vals)
    g = np.zeros_like(t_vals)
    b = np.zeros_like(t_vals)
    a = np.zeros_like(t_vals)

    temps = [s[0] for s in stops]
    for ch_idx, arr in enumerate((r, g, b, a)):
        vals = [s[1][ch_idx] for s in stops]
        arr[:] = np.interp(t_vals, temps, vals)

    rgba[mask, 0] = np.clip(r, 0, 255).astype(np.uint8)
    rgba[mask, 1] = np.clip(g, 0, 255).astype(np.uint8)
    rgba[mask, 2] = np.clip(b, 0, 255).astype(np.uint8)
    rgba[mask, 3] = np.clip(a, 0, 255).astype(np.uint8)
    return rgba


# =========================
# PROCESO PRINCIPAL
# =========================
def main():
    nc_file, key = descargar_ultimo_c13()
    ts_utc = extraer_timestamp_utc(key)
    ts_hoa = ts_utc - timedelta(hours=3)
    ts_hoa_str = ts_hoa.strftime("%Y-%m-%d %H:%M HOA")

    ds = xr.open_dataset(nc_file)
    lat, lon = calcular_lat_lon(ds)
    cmi = ds["CMI"].values - 273.15  # Kelvin -> Celsius
    ds.close()

    # Máscara del recorte geográfico
    region = (
        (lat >= LAT_MIN) & (lat <= LAT_MAX) &
        (lon >= LON_MIN) & (lon <= LON_MAX)
    )
    rows = np.where(region.any(axis=1))[0]
    cols = np.where(region.any(axis=0))[0]
    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1

    temp_crop = cmi[r0:r1, c0:c1]
    lat_crop = lat[r0:r1, c0:c1]
    lon_crop = lon[r0:r1, c0:c1]

    # Guardar imagen PNG transparente
    rgba = colorizar_ir(temp_crop)
    Image.fromarray(rgba, mode="RGBA").save(IMG_PATH)

    # Detección de núcleos convectivos (< -50 °C)
    mascara_celdas = np.isfinite(temp_crop) & (temp_crop <= UMBRAL_C)
    etiquetado, n_celdas = ndimage.label(mascara_celdas)

    celdas_actuales = []
    for i in range(1, n_celdas + 1):
        m = etiquetado == i
        px = int(m.sum())
        if px < MIN_PIXELES_CELDA:
            continue
        t_min = float(np.nanmin(temp_crop[m]))
        lat_c = float(np.nanmean(lat_crop[m]))
        lon_c = float(np.nanmean(lon_crop[m]))
        celdas_actuales.append({
            "id": len(celdas_actuales) + 1,
            "lat": round(lat_c, 3),
            "lon": round(lon_c, 3),
            "temp_min_c": round(t_min, 1),
            "pixeles": px,
            "velocidad_kmh": None,
            "rumbo_grados": None,
            "rumbo_texto": "N/D",
        })

    # Seguimiento contra estado anterior
    if os.path.exists(ESTADO_PATH):
        with open(ESTADO_PATH, "r", encoding="utf-8") as f:
            prev = json.load(f)

        prev_ts = datetime.fromisoformat(prev["timestamp_utc"])
        diff_min = (ts_utc - prev_ts).total_seconds() / 60.0
        print(f"Diferencia temporal con corrida anterior: {diff_min:.1f} min")

        if DIFF_MIN_MINUTOS <= diff_min <= DIFF_MAX_MINUTOS:
            prev_celdas = prev.get("celdas", [])
            dist_max_km = VEL_MAX_KMH * (diff_min / 60.0)
            usadas = set()

            for c in celdas_actuales:
                mejor_idx = None
                mejor_dist = float("inf")
                for idx_p, p in enumerate(prev_celdas):
                    if idx_p in usadas:
                        continue
                    d = haversine_km(p["lat"], p["lon"], c["lat"], c["lon"])
                    if d < mejor_dist:
                        mejor_dist = d
                        mejor_idx = idx_p

                if mejor_idx is not None and mejor_dist <= dist_max_km:
                    usadas.add(mejor_idx)
                    p = prev_celdas[mejor_idx]
                    vel_kmh = mejor_dist / (diff_min / 60.0)
                    if VEL_MIN_KMH <= vel_kmh <= VEL_MAX_KMH:
                        brng, r_txt = calcular_rumbo(p["lat"], p["lon"], c["lat"], c["lon"])
                        c["velocidad_kmh"] = round(vel_kmh)
                        c["rumbo_grados"] = round(brng)
                        c["rumbo_texto"] = r_txt
        else:
            print("Diferencia temporal fuera de ventana. No se calculan flechas.")

    # Guardar JSON público para el mapa
    salida_publica = {
        "actualizado_hoa": ts_hoa_str,
        "bounds": [
            [float(np.nanmin(lat_crop)), float(np.nanmin(lon_crop))],
            [float(np.nanmax(lat_crop)), float(np.nanmax(lon_crop))],
        ],
        "celdas": celdas_actuales,
    }
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(salida_publica, f, ensure_ascii=False, indent=2)

    # Guardar estado actual para la próxima comparación
    estado_nuevo = {
        "timestamp_utc": ts_utc.isoformat(),
        "celdas": celdas_actuales,
    }
    with open(ESTADO_PATH, "w", encoding="utf-8") as f:
        json.dump(estado_nuevo, f, ensure_ascii=False, indent=2)

    # Limpiar archivo temporal NetCDF
    if os.path.exists(nc_file):
        os.remove(nc_file)

    print(f"OK | {ts_hoa_str} | Celdas detectadas: {len(celdas_actuales)}")


if __name__ == "__main__":
    main()
