"""
Descarga y construcción del dataset base (Fase 1)
Escenario 10: Predicción de demanda de transporte público (Crespo Romero Bonny Alberto)

Fuentes oficiales públicas:
1. MTA Bus Hourly Ridership: 2020-2024 (New York State Open Data - data.ny.gov, ID: kv7t-n8in)
2. Open-Meteo Historical Weather API (ERA5/NOAA reanalysis para Nueva York, 2024)

Salida:
- data/raw/mta_bus_ridership_weather_2024.csv
"""

from pathlib import Path
import time
import urllib.parse
import urllib.request
import json
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MTA_ENDPOINT = "https://data.ny.gov/resource/kv7t-n8in.json"
WEATHER_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"

# Selección balanceada de 18 rutas reales de buses de NYC cubriendo los 5 distritos
# y distintos tipos de servicio (Local, Select Bus Service '+', Express 'SIM').
# Se validará dinámicamente su presencia en 2024; si alguna cambia de nombre, se toman las top por distrito.
BOROUGH_PREFIXES = {
    "Manhattan": ("M", 4),
    "Brooklyn": ("B", 4),
    "Queens": ("Q", 4),
    "Bronx": ("BX", 4),
    "Staten Island": ("S", 2),
}


def fetch_json(url: str, retries: int = 3, timeout: int = 60):
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Academic ML Project)"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            if attempt == retries:
                raise
            print(f"  [Aviso] Reintento {attempt}/{retries} tras error: {exc}")
            time.sleep(2 * attempt)


def get_top_routes_2024() -> list[str]:
    """Consulta las rutas con mayor volumen en 2024 para seleccionar 18 rutas representativas de los 5 distritos."""
    params = urllib.parse.urlencode({
        "$select": "bus_route, sum(ridership) as total_riders",
        "$where": "transit_timestamp >= '2024-01-01T00:00:00' AND transit_timestamp < '2025-01-01T00:00:00'",
        "$group": "bus_route",
        "$order": "total_riders DESC",
        "$limit": 200,
    })
    rows = fetch_json(f"{MTA_ENDPOINT}?{params}")

    selected: list[str] = []
    counts = {b: 0 for b in BOROUGH_PREFIXES}

    for row in rows:
        route = str(row.get("bus_route", "")).strip()
        if not route:
            continue
        # Clasificación oficial MTA por prefijo
        if route.startswith("BX"):
            borough = "Bronx"
        elif route.startswith("SIM") or route.startswith("S"):
            borough = "Staten Island"
        elif route.startswith("M"):
            borough = "Manhattan"
        elif route.startswith("B") and not route.startswith("BX") and not route.startswith("BM"):
            borough = "Brooklyn"
        elif route.startswith("Q") and not route.startswith("QM"):
            borough = "Queens"
        else:
            continue

        _, target_n = BOROUGH_PREFIXES[borough]
        if counts[borough] < target_n:
            selected.append(route)
            counts[borough] += 1

        if all(counts[b] >= BOROUGH_PREFIXES[b][1] for b in BOROUGH_PREFIXES):
            break

    print(f"Rutas seleccionadas ({len(selected)}): {selected}")
    return selected


def download_mta_2024(routes: list[str]) -> pd.DataFrame:
    """Descarga datos horarios agregados por (timestamp, ruta, método de pago) para 2024."""
    route_in = ", ".join(f"'{r}'" for r in routes)
    all_records = []
    limit = 50000
    offset = 0

    print("Descargando datos reales de MTA Bus Hourly Ridership (2024)...")
    while True:
        params = urllib.parse.urlencode({
            "$select": (
                "transit_timestamp, bus_route, payment_method, "
                "sum(ridership) as ridership, sum(transfers) as transfers, "
                "count(*) as fare_categories_active"
            ),
            "$where": (
                "transit_timestamp >= '2024-01-01T00:00:00' "
                "AND transit_timestamp < '2025-01-01T00:00:00' "
                f"AND bus_route IN ({route_in})"
            ),
            "$group": "transit_timestamp, bus_route, payment_method",
            "$order": "transit_timestamp ASC, bus_route ASC",
            "$limit": limit,
            "$offset": offset,
        })
        batch = fetch_json(f"{MTA_ENDPOINT}?{params}", timeout=90)
        if not batch:
            break
        all_records.extend(batch)
        print(f"  Lote descargado: offset={offset:,}, registros={len(batch):,} (acumulado={len(all_records):,})")
        if len(batch) < limit:
            break
        offset += limit

    df_raw = pd.DataFrame(all_records)
    df_raw["ridership"] = pd.to_numeric(df_raw["ridership"], errors="coerce")
    df_raw["transfers"] = pd.to_numeric(df_raw["transfers"], errors="coerce")
    df_raw["fare_categories_active"] = pd.to_numeric(df_raw["fare_categories_active"], errors="coerce")
    df_raw["transit_timestamp"] = pd.to_datetime(df_raw["transit_timestamp"])

    # Consolidación a nivel (transit_timestamp, bus_route) preservando desglose OMNY vs MetroCard
    # (deja valores nulos reales cuando un método de pago no registró viajes en esa hora)
    pivot_pay = df_raw.pivot_table(
        index=["transit_timestamp", "bus_route"],
        columns="payment_method",
        values="ridership",
        aggfunc="sum",
    ).reset_index()
    pivot_pay.columns.name = None
    rename_map = {}
    for col in pivot_pay.columns:
        low = str(col).lower()
        if "omny" in low:
            rename_map[col] = "omny_ridership"
        elif "metrocard" in low:
            rename_map[col] = "metrocard_ridership"
    pivot_pay = pivot_pay.rename(columns=rename_map)

    agg_total = (
        df_raw.groupby(["transit_timestamp", "bus_route"], as_index=False)
        .agg(
            ridership=("ridership", "sum"),
            transfers=("transfers", "sum"),
            fare_categories_active=("fare_categories_active", "sum"),
        )
    )

    df_mta = agg_total.merge(pivot_pay, on=["transit_timestamp", "bus_route"], how="left")
    return df_mta


def download_nyc_weather_2024() -> pd.DataFrame:
    """Descarga el historial climático horario oficial de Nueva York (2024) desde Open-Meteo Archive."""
    print("Descargando clima horario oficial de Nueva York (2024) desde Open-Meteo...")
    params = urllib.parse.urlencode({
        "latitude": 40.7128,
        "longitude": -74.0060,
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "apparent_temperature",
            "precipitation",
            "rain",
            "snowfall",
            "weather_code",
            "cloud_cover",
            "surface_pressure",
            "wind_speed_10m",
        ]),
        "timezone": "America/New_York",
    })
    data = fetch_json(f"{WEATHER_ENDPOINT}?{params}", timeout=60)
    hourly = data["hourly"]
    df_w = pd.DataFrame(hourly)
    df_w["transit_timestamp"] = pd.to_datetime(df_w["time"])
    df_w = df_w.drop(columns=["time"])
    df_w = df_w.rename(columns={
        "temperature_2m": "temperature_c",
        "relative_humidity_2m": "relative_humidity_pct",
        "apparent_temperature": "apparent_temperature_c",
        "precipitation": "precipitation_mm",
        "rain": "rain_mm",
        "snowfall": "snowfall_cm",
        "cloud_cover": "cloud_cover_pct",
        "surface_pressure": "surface_pressure_hpa",
        "wind_speed_10m": "wind_speed_kmh",
    })
    return df_w


def map_borough(route: str) -> str:
    if route.startswith("BX"):
        return "Bronx"
    if route.startswith("SIM") or route.startswith("S"):
        return "Staten Island"
    if route.startswith("M"):
        return "Manhattan"
    if route.startswith("B"):
        return "Brooklyn"
    if route.startswith("Q"):
        return "Queens"
    return "Other"


def map_service_type(route: str) -> str:
    if route.endswith("+"):
        return "Select Bus Service"
    if route.startswith("SIM") or route.startswith("BM") or route.startswith("QM"):
        return "Express"
    return "Local"


def map_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def map_weather_category(code) -> str:
    if pd.isna(code):
        return None
    code = int(code)
    if code == 0:
        return "Clear"
    if code in (1, 2, 3):
        return "Cloudy"
    if code in (45, 48):
        return "Fog"
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99):
        return "Rain"
    if code in (71, 73, 75, 77, 85, 86):
        return "Snow"
    return "Other"


def main():
    routes = get_top_routes_2024()
    df_mta = download_mta_2024(routes)
    df_weather = download_nyc_weather_2024()

    df = df_mta.merge(df_weather, on="transit_timestamp", how="left")

    # Variables derivadas del dominio y calendario
    df["borough"] = df["bus_route"].apply(map_borough)
    df["service_type"] = df["bus_route"].apply(map_service_type)
    df["hour"] = df["transit_timestamp"].dt.hour
    df["day_of_week"] = df["transit_timestamp"].dt.dayofweek
    df["day_name"] = df["transit_timestamp"].dt.day_name()
    df["month"] = df["transit_timestamp"].dt.month
    df["season"] = df["month"].apply(map_season)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["weather_category"] = df["weather_code"].apply(map_weather_category)
    df = df.drop(columns=["weather_code"])

    # Orden limpio de columnas
    cols = [
        "transit_timestamp",
        "bus_route",
        "borough",
        "service_type",
        "season",
        "day_name",
        "weather_category",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "ridership",
        "transfers",
        "omny_ridership",
        "metrocard_ridership",
        "fare_categories_active",
        "temperature_c",
        "apparent_temperature_c",
        "relative_humidity_pct",
        "precipitation_mm",
        "rain_mm",
        "snowfall_cm",
        "wind_speed_kmh",
        "cloud_cover_pct",
        "surface_pressure_hpa",
    ]
    df = df[[c for c in cols if c in df.columns]]

    out_path = RAW_DIR / "mta_bus_ridership_weather_2024.csv"
    df.to_csv(out_path, index=False)

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()

    print("\n=== RESUMEN DEL DATASET DESCARGADO ===")
    print(f"Archivo: {out_path}")
    print(f"Dimensiones: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    print(f"Rango temporal: {df['transit_timestamp'].min()} -> {df['transit_timestamp'].max()}")
    print(f"Variables categóricas ({len(cat_cols)}): {cat_cols}")
    print(f"Variables numéricas ({len(num_cols)}): {num_cols}")
    print("\nValores nulos por columna (>0):")
    nulls = df.isna().sum()
    print(nulls[nulls > 0] if (nulls > 0).any() else "Ninguno")


if __name__ == "__main__":
    main()
