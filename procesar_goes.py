import os
import json
import math
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
import numpy as np
import xarray as xr
from PIL import Image
from scipy.ndimage import label, center_of_mass

# ==============================================================================
# CONFIGURACIÓN SATEM - GOES-19 (PROVINCIA DE BUENOS AIRES)
# ==============================================================================
BUCKET_NAME = "noaa-goes19"
PRODUCT_PREFIX = "ABI-L2-CMIPF"  # Full Disk Cloud & Moisture Imagery
CHANNEL = "M6C13"                # Canal 13: Infrarrojo limpio 10.3 µm (día/noche)

# Límites geográficos de recorte (Provincia de Buenos Aires + costa/mar cercano)
LAT_MIN, LAT_MAX = -41.5, -33.0
LON_MIN, LON_MAX = -64.0, -55.5

# Resolución de la imagen de salida (píxeles en grilla lat/lon regular)
GRID_HEIGHT = 425  # ~0.02° por píxel (~2 km)
GRID_WIDTH = 425

# Umbrales meteorológicos
TEMP_MIN_VISIBLE_C = -30.0  # Todo lo más cálido que esto queda transparente
TEMP_CELDA_C = -50.0        # Umbral para detectar núcleos convectivos
MIN_PIXELES_CELDA = 12      # Filtra ruido o nubes muy chicas (~50 km² aprox.)
MAX_DIST_TRACKING_KM = 60.0 # Distancia máxima entre corridas para emparejar celdas

# Carpetas de salida (estructura pensada para subir /web directo a Netlify)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "web" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = DATA_DIR / "ultima_ir.png"
OUT_JSON = DATA_DIR / "celdas_actuales.json"
STATE_FILE = BASE_DIR / "estado_anterior.json"

HOA_TZ = timezone(timedelta(hours=-3))


# ==============================================================================
# FUNCIONES AUXILIARES
# ==============================================================================
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def calcular_rumbo(lat1, lon1, lat2, lon2):
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    x = math.sin(dlambda) * math.cos(phi2)
    y = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    rumbo = (math.degrees(math.atan2(x, y)) + 360) % 360

    direcciones = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
    idx = int((rumbo + 22.5) // 45) % 8
    return round(rumbo, 1), direcciones[idx]


def estimar_tope_km(temp_c):
    """Estimación rápida de altura de tope nuboso para latitudes medias (atmósfera tipo)."""
    if temp_c >= -30:
        return 7.0
    if temp_c >= -45:
        return round(7.0 + ((-30 - temp_c) / 15.0) * 2.5, 1)
    if temp_c >= -60:
        return round(9.5 + ((-45 - temp_c) / 15.0) * 3.0, 1)
    if temp_c >= -72:
        return round(12.5 + ((-60 - temp_c) / 12.0) * 2.5, 1)
    return round(min(18.0, 15.0 + (-72 - temp_c) * 0.2), 1)


def buscar_ultimo_archivo_s3(s3_client):
    """Busca el archivo más reciente del Canal 13 probando la hora UTC actual y la anterior."""
    ahora_utc = datetime.now(timezone.utc)
    candidatos = []

    for delta_horas in (0, 1, 2):
        dt = ahora_utc - timedelta(hours=delta_horas)
        dia_juliano = dt.strftime("%j")
        prefijo = f"{PRODUCT_PREFIX}/{dt.year}/{dia_juliano}/{dt.hour:02d}/"

        resp = s3_client.list_objects_v2(Bucket=BUCKET_NAME, Prefix=prefijo)
        for obj in resp.get("Contents", []):
            key = obj["Key"]
            if CHANNEL in key and key.endswith(".nc"):
                candidatos.append((obj["LastModified"], key))

        if candidatos:
            break

    if not candidatos:
        raise RuntimeError(
            f"No se encontraron archivos {CHANNEL} en s3://{BUCKET_NAME}/{PRODUCT_PREFIX} en las últimas 3 horas."
        )

    candidatos.sort(key=lambda x: x[0], reverse=True)
    return candidatos[0][1]


def latlon_a_abi_xy(lat_grid, lon_grid, proj_info):
    """Convierte mallas de lat/lon a ángulos de escaneo (x, y) de la proyección geostacionaria GOES."""
    r_eq = float(proj_info.attrs["semi_major_axis"])
    r_pol = float(proj_info.attrs["semi_minor_axis"])
    h = float(proj_info.attrs["perspective_point_height"]) + r_eq
    lon_0 = math.radians(float(proj_info.attrs["longitude_of_projection_origin"]))

    phi = np.radians(lat_grid)
    lam = np.radians(lon_grid)

    e2 = (r_eq**2 - r_pol**2) / (r_eq**2)
    phi_c = np.arctan((r_pol**2 / r_eq**2) * np.tan(phi))
    r_c = r_pol / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)

    s_x = h - r_c * np.cos(phi_c) * np.cos(lam - lon_0)
    s_y = -r_c * np.cos(phi_c) * np.sin(lam - lon_0)
    s_z = r_c * np.sin(phi_c)

    # Chequeo de visibilidad desde el satélite
    visible = h * (h - s_x) >= (s_y**2 + (r_eq**2 / r_pol**2) * s_z**2)

    y = np.arctan(s_z / s_x)
    x = np.arcsin(-s_y / np.sqrt(s_x**2 + s_y**2 + s_z**2))
    return x, y, visible


def temp_a_rgba(temp_c):
    """
    Convierte matriz 2D de temperaturas (°C) a imagen RGBA transparente de alto contraste.
    - > -30 °C: totalmente transparente
    - -30 a -45 °C: cian/azul semitransparente
    - -45 a -55 °C: verde/amarillo
    - -55 a -65 °C: naranja/rojo
    - < -65 °C: magenta/blanco (topes muy fríos / tormenta severa)
    """
    h, w = temp_c.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # Puntos de control ordenados de más cálido a más frío
    umbrales = [-30.0, -42.0, -52.0, -62.0, -72.0]
    colores = [
        (70, 150, 255, 110),   # Azul claro (nube alta)
        (0, 220, 180, 165),    # Cian-verde
        (255, 220, 0, 200),    # Amarillo (convección)
        (255, 70, 0, 225),     # Rojo-naranja (tormenta fuerte)
        (230, 0, 200, 245),    # Magenta (topes extremos)
    ]

    valid = np.isfinite(temp_c) & (temp_c <= TEMP_MIN_VISIBLE_C)
    if not np.any(valid):
        return rgba

    t_vals = temp_c[valid]
    r = np.interp(t_vals, umbrales[::-1], [c[0] for c in colores[::-1]])
    g = np.interp(t_vals, umbrales[::-1], [c[1] for c in colores[::-1]])
    b = np.interp(t_vals, umbrales[::-1], [c[2] for c in colores[::-1]])
    a = np.interp(t_vals, umbrales[::-1], [c[3] for c in colores[::-1]])

    rgba[valid, 0] = r.astype(np.uint8)
    rgba[valid, 1] = g.astype(np.uint8)
    rgba[valid, 2] = b.astype(np.uint8)
    rgba[valid, 3] = a.astype(np.uint8)
    return rgba


def detectar_y_seguir_celdas(temp_c, lats, lons, timestamp_iso, estado_anterior):
    """Identifica núcleos < TEMP_CELDA_C y calcula rumbo/velocidad comparando con la corrida previa."""
    mascara = np.isfinite(temp_c) & (temp_c <= TEMP_CELDA_C)
    etiquetas, num_objetos = label(mascara)

    celdas_actuales = []
    # Área aproximada por píxel en el centro de Buenos Aires (~37°S)
    dlat_km = abs(LAT_MAX - LAT_MIN) / GRID_HEIGHT * 111.0
    dlon_km = abs(LON_MAX - LON_MIN) / GRID_WIDTH * 111.0 * math.cos(math.radians(-37.0))
    area_pixel_km2 = dlat_km * dlon_km

    # Diferencia temporal en horas respecto a la corrida anterior
    dt_horas = None
    prev_celdas = []
    if estado_anterior and "timestamp_utc" in estado_anterior:
        try:
            prev_dt = datetime.fromisoformat(estado_anterior["timestamp_utc"])
            curr_dt = datetime.fromisoformat(timestamp_iso)
            diff_min = (curr_dt - prev_dt).total_seconds() / 60.0
            if 5.0 <= diff_min <= 90.0:
                dt_horas = diff_min / 60.0
                prev_celdas = estado_anterior.get("celdas", [])
        except ValueError:
            pass

    contador = 1
    for i in range(1, num_objetos + 1):
        indices = etiquetas == i
        cant_pixeles = int(np.sum(indices))
        if cant_pixeles < MIN_PIXELES_CELDA:
            continue

        cy, cx = center_of_mass(indices)
        lat_c = float(lats[int(round(cy))])
        lon_c = float(lons[int(round(cx))])
        temp_min = float(np.nanmin(temp_c[indices]))
        area_km2 = int(round(cant_pixeles * area_pixel_km2))

        velocidad_kmh = None
        rumbo_grados = None
        rumbo_texto = "N/D"

        if dt_horas and prev_celdas:
            mejor_dist = float("inf")
            mejor_prev = None
            for pc in prev_celdas:
                dist = haversine_km(pc["lat"], pc["lon"], lat_c, lon_c)
                if dist < mejor_dist:
                    mejor_dist = dist
                    mejor_prev = pc

            # Permitir hasta MAX_DIST_TRACKING_KM escalado al tiempo transcurrido
            if mejor_prev and mejor_dist <= MAX_DIST_TRACKING_KM * (dt_horas / (10.0 / 60.0)):
                velocidad_kmh = int(round(mejor_dist / dt_horas))
                if velocidad_kmh >= 5:
                    rumbo_grados, rumbo_texto = calcular_rumbo(
                        mejor_prev["lat"], mejor_prev["lon"], lat_c, lon_c
                    )
                else:
                    rumbo_texto = "Cuasi estacionaria"

        celdas_actuales.append(
            {
                "id": f"C{contador:02d}",
                "lat": round(lat_c, 3),
                "lon": round(lon_c, 3),
                "temp_min_c": round(temp_min, 1),
                "tope_aprox_km": estimar_tope_km(temp_min),
                "velocidad_kmh": velocidad_kmh,
                "rumbo_grados": rumbo_grados,
                "rumbo_texto": rumbo_texto,
                "area_km2": area_km2,
            }
        )
        contador += 1

    # Ordenar primero por las tormentas más intensas (temperatura más fría)
    celdas_actuales.sort(key=lambda c: c["temp_min_c"])
    return celdas_actuales


# ==============================================================================
# EJECUCIÓN PRINCIPAL
# ==============================================================================
def main():
    print("[1/5] Conectando a NOAA GOES-19 (AWS S3 público)...")
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    key = buscar_ultimo_archivo_s3(s3)
    print(f"      Último archivo detectado: {key}")

    with tempfile.TemporaryDirectory() as tmpdir:
        local_nc = Path(tmpdir) / "goes19_c13.nc"
        print("[2/5] Descargando archivo NetCDF...")
        s3.download_file(BUCKET_NAME, key, str(local_nc))

        print("[3/5] Recortando y reproyectando a Provincia de Buenos Aires...")
        ds = xr.open_dataset(local_nc)
        try:
            proj = ds["goes_imager_projection"]
            time_coverage_end = str(ds.attrs.get("time_coverage_end", ""))
            if time_coverage_end.endswith("Z"):
                dt_utc = datetime.fromisoformat(time_coverage_end.replace("Z", "+00:00"))
            else:
                dt_utc = datetime.now(timezone.utc)

            # Crear grilla regular lat/lon (de norte a sur para que la imagen PNG quede derecha)
            lats = np.linspace(LAT_MAX, LAT_MIN, GRID_HEIGHT)
            lons = np.linspace(LON_MIN, LON_MAX, GRID_WIDTH)
            lon_grid, lat_grid = np.meshgrid(lons, lats)

            x_target, y_target, visible = latlon_a_abi_xy(lat_grid, lon_grid, proj)

            x_arr = ds["x"].values
            y_arr = ds["y"].values

            # Mapear cada punto lat/lon al píxel más cercano del sensor GOES
            # (x suele ir ascendente, y descendente en Full Disk)
            ix = np.searchsorted(x_arr, x_target.ravel())
            ix = np.clip(ix, 0, len(x_arr) - 1)

            if y_arr[0] > y_arr[-1]:
                iy = np.searchsorted(-y_arr, -y_target.ravel())
            else:
                iy = np.searchsorted(y_arr, y_target.ravel())
            iy = np.clip(iy, 0, len(y_arr) - 1)

            cmi = ds["CMI"].values  # Temperatura de brillo en Kelvin
            temp_k = cmi[iy, ix].reshape((GRID_HEIGHT, GRID_WIDTH))
            temp_k = np.where(visible, temp_k, np.nan)
            temp_c = temp_k - 273.15
        finally:
            ds.close()

    print("[4/5] Generando imagen PNG transparente y detectando celdas...")
    rgba = temp_a_rgba(temp_c)
    Image.fromarray(rgba, mode="RGBA").save(OUT_PNG, optimize=True)

    # Cargar estado previo si existe
    estado_anterior = None
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                estado_anterior = json.load(f)
        except Exception:
            estado_anterior = None

    timestamp_utc_iso = dt_utc.isoformat()
    celdas = detectar_y_seguir_celdas(temp_c, lats, lons, timestamp_utc_iso, estado_anterior)

    dt_hoa = dt_utc.astimezone(HOA_TZ)
    payload = {
        "actualizado_hoa": dt_hoa.strftime("%Y-%m-%d %H:%M"),
        "actualizado_utc": dt_utc.strftime("%Y-%m-%d %H:%M"),
        "fuente": "NOAA GOES-19 ABI C13 (10.3 µm)",
        "archivo_origen": key.split("/")[-1],
        "bounds": [[LAT_MIN, LON_MIN], [LAT_MAX, LON_MAX]],
        "imagen_ir": "data/ultima_ir.png",
        "cantidad_celdas": len(celdas),
        "celdas": celdas,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {"timestamp_utc": timestamp_utc_iso, "celdas": celdas},
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[5/5] Listo ({dt_hoa.strftime('%H:%M')} HOA). Celdas activas: {len(celdas)}")
    print(f"      PNG : {OUT_PNG}")
    print(f"      JSON: {OUT_JSON}")


if __name__ == "__main__":
    main()
