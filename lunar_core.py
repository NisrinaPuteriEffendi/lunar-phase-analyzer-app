
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from skyfield.api import load, wgs84
from skyfield.framelib import true_equator_and_equinox_of_date


# ============================================================
# 1. PENGATURAN DIREKTORI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

SHEET_NAME = "Data Hasil Pengolahan"

DATASET_FILENAME = "dataset_moon_phase (1).xlsx"

MODEL_FILES = {
    "illumination": "illumination_model.joblib",
    "distance": "distance_model.joblib",
    "phase": "phase_classifier.joblib",
}

METADATA_FILENAME = "model_metadata.json"

# Lokasi pengamatan tetap Bandung.
OBSERVATION_LATITUDE = -6.9175
OBSERVATION_LONGITUDE = 107.6191
OBSERVATION_TIMEZONE = "Asia/Jakarta"


# ============================================================
# 2. STRUKTUR DATASET
# ============================================================

REQUIRED_COLUMNS = [
    "Tanggal (00:00 TDB)",
    "Sudut fase Bulan (derajat)",
    "Iluminasi (%)",
    "Fase Bulan",
    "Jarak Bulan (km)",
]

FEATURE_COLUMNS = [
    "synodic_sin",
    "synodic_cos",
    "anomalistic_sin",
    "anomalistic_cos",
    "annual_sin",
    "annual_cos",
]


# ============================================================
# 3. MEMUAT DATASET
# ============================================================

@lru_cache(maxsize=1)
def load_dataset():

    preferred_file = DATA_DIR / DATASET_FILENAME

    if preferred_file.exists():
        dataset_file = preferred_file

    else:
        available_files = sorted(DATA_DIR.glob("*.xlsx"))

        if not available_files:
            raise FileNotFoundError(
                "Dataset Excel tidak ditemukan di folder data."
            )

        dataset_file = available_files[0]

    df = pd.read_excel(
        dataset_file,
        sheet_name=SHEET_NAME
    )

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Kolom dataset tidak lengkap: "
            + ", ".join(missing_columns)
        )

    df["Tanggal (00:00 TDB)"] = pd.to_datetime(
        df["Tanggal (00:00 TDB)"],
        errors="coerce"
    )

    numeric_columns = [
        "Sudut fase Bulan (derajat)",
        "Iluminasi (%)",
        "Jarak Bulan (km)",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["Fase Bulan"] = (
        df["Fase Bulan"]
        .astype(str)
        .str.strip()
    )

    df = df.dropna(
        subset=REQUIRED_COLUMNS
    )

    df = df.sort_values(
        "Tanggal (00:00 TDB)"
    ).reset_index(drop=True)

    return df


# ============================================================
# 4. MEMBUAT FITUR MACHINE LEARNING
# ============================================================

def create_features(dates):

    dates = pd.DatetimeIndex(
        pd.to_datetime(dates)
    )

    # Periode siklus sinodis Bulan.
    synodic_period = 29.530588

    # Periode siklus anomalistik Bulan.
    anomalistic_period = 27.55455

    # Periode tahunan Bumi.
    annual_period = 365.2425

    synodic_epoch = pd.Timestamp(
        "2000-01-06 18:14:00"
    )

    anomalistic_epoch = pd.Timestamp(
        "2000-01-01 00:00:00"
    )

    annual_epoch = pd.Timestamp(
        "2000-01-01 00:00:00"
    )

    synodic_days = (
        (dates - synodic_epoch)
        .total_seconds()
        / 86400
    )

    anomalistic_days = (
        (dates - anomalistic_epoch)
        .total_seconds()
        / 86400
    )

    annual_days = (
        (dates - annual_epoch)
        .total_seconds()
        / 86400
    )

    synodic_angle = (
        2 * np.pi * synodic_days
        / synodic_period
    )

    anomalistic_angle = (
        2 * np.pi * anomalistic_days
        / anomalistic_period
    )

    annual_angle = (
        2 * np.pi * annual_days
        / annual_period
    )

    features = pd.DataFrame({

        "synodic_sin": np.sin(
            synodic_angle
        ),

        "synodic_cos": np.cos(
            synodic_angle
        ),

        "anomalistic_sin": np.sin(
            anomalistic_angle
        ),

        "anomalistic_cos": np.cos(
            anomalistic_angle
        ),

        "annual_sin": np.sin(
            annual_angle
        ),

        "annual_cos": np.cos(
            annual_angle
        ),

    })

    return features[FEATURE_COLUMNS]


# ============================================================
# 5. MEMUAT MODEL MACHINE LEARNING
# ============================================================

@lru_cache(maxsize=1)
def load_models():

    models = {}

    for model_name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model {filename} tidak ditemukan "
                f"di folder models."
            )

        models[model_name] = joblib.load(
            model_path
        )

    metadata_path = (
        MODEL_DIR / METADATA_FILENAME
    )

    if metadata_path.exists():

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

    else:
        metadata = {}

    return models, metadata


# ============================================================
# 6. PREDIKSI MACHINE LEARNING
# ============================================================

@lru_cache(maxsize=512)
def _predict_moon_cached(target_date_string):

    target_date = pd.Timestamp(
        target_date_string
    )

    models, metadata = load_models()

    features = create_features(
        [target_date]
    )

    illumination_prediction = float(
        np.asarray(
            models["illumination"].predict(
                features
            )
        ).reshape(-1)[0]
    )

    distance_prediction = float(
        np.asarray(
            models["distance"].predict(
                features
            )
        ).reshape(-1)[0]
    )

    phase_prediction = models["phase"].predict(
        features
    )[0]

    phase_probabilities = {}

    phase_model = models["phase"]

    if hasattr(
        phase_model,
        "predict_proba"
    ):

        probabilities = (
            phase_model.predict_proba(
                features
            )[0]
        )

        if hasattr(
            phase_model,
            "classes_"
        ):

            phase_probabilities = {
                str(label): float(probability)
                for label, probability in zip(
                    phase_model.classes_,
                    probabilities
                )
            }

    return {

        "date": target_date.strftime(
            "%Y-%m-%d"
        ),

        "predicted_illumination": float(
            np.clip(
                illumination_prediction,
                0,
                100
            )
        ),

        "predicted_distance": (
            distance_prediction
        ),

        "predicted_phase": str(
            phase_prediction
        ),

        "phase_probabilities": (
            phase_probabilities
        ),

        "model_metadata": metadata,

    }


def predict_moon(target_date):

    normalized_date = pd.Timestamp(
        target_date
    ).strftime("%Y-%m-%d")

    return _predict_moon_cached(
        normalized_date
    )


# ============================================================
# 7. INFORMASI DATASET
# ============================================================

def get_dataset_information():

    df = load_dataset()

    return {

        "total_records": len(df),

        "start_date": (
            df["Tanggal (00:00 TDB)"]
            .min()
            .strftime("%Y-%m-%d")
        ),

        "end_date": (
            df["Tanggal (00:00 TDB)"]
            .max()
            .strftime("%Y-%m-%d")
        ),

        "columns": list(df.columns),

    }


# ============================================================
# 8. MEMUAT MESIN ASTRONOMI SKYFIELD
# ============================================================

@lru_cache(maxsize=1)
def load_astronomy_engine():

    ephemeris = load("de421.bsp")

    timescale = load.timescale()

    earth = ephemeris["earth"]
    moon = ephemeris["moon"]
    sun = ephemeris["sun"]

    return (
        ephemeris,
        timescale,
        earth,
        moon,
        sun
    )


# ============================================================
# 9. MENENTUKAN NAMA FASE BULAN
# ============================================================

def get_phase_name(elongation_degrees):

    elongation = (
        float(elongation_degrees) % 360
    )

    if (
        elongation >= 337.5
        or elongation < 22.5
    ):
        return "New Moon"

    elif elongation < 67.5:
        return "Waxing Crescent"

    elif elongation < 112.5:
        return "First Quarter"

    elif elongation < 157.5:
        return "Waxing Gibbous"

    elif elongation < 202.5:
        return "Full Moon"

    elif elongation < 247.5:
        return "Waning Gibbous"

    elif elongation < 292.5:
        return "Last Quarter"

    else:
        return "Waning Crescent"


# ============================================================
# 10. PERHITUNGAN OBSERVASI ASTRONOMI
# ============================================================

@lru_cache(maxsize=512)
def calculate_lunar_observation(
    observation_date,
    observation_time,
    latitude=OBSERVATION_LATITUDE,
    longitude=OBSERVATION_LONGITUDE,
    timezone_name=OBSERVATION_TIMEZONE
):

    latitude = float(latitude)
    longitude = float(longitude)

    if not -90 <= latitude <= 90:
        raise ValueError(
            "Latitude harus berada antara -90 dan 90."
        )

    if not -180 <= longitude <= 180:
        raise ValueError(
            "Longitude harus berada antara -180 dan 180."
        )

    local_timezone = ZoneInfo(
        timezone_name
    )

    local_datetime = datetime.strptime(
        f"{observation_date} {observation_time}",
        "%Y-%m-%d %H:%M"
    )

    local_datetime = local_datetime.replace(
        tzinfo=local_timezone
    )

    utc_datetime = local_datetime.astimezone(
        timezone.utc
    )

    (
        ephemeris,
        timescale,
        earth,
        moon,
        sun
    ) = load_astronomy_engine()

    observation_time_utc = timescale.from_datetime(
        utc_datetime
    )

    # --------------------------------------------------------
    # A. POSISI PENGAMAT DI BANDUNG
    # --------------------------------------------------------

    observer = (
        earth
        + wgs84.latlon(
            latitude_degrees=latitude,
            longitude_degrees=longitude
        )
    )

    # --------------------------------------------------------
    # B. POSISI BULAN DARI BANDUNG
    # --------------------------------------------------------

    apparent_moon = (
        observer
        .at(observation_time_utc)
        .observe(moon)
        .apparent()
    )

    altitude, azimuth, topocentric_distance = (
        apparent_moon.altaz()
    )

    altitude_degrees = float(
        altitude.degrees
    )

    azimuth_degrees = float(
        azimuth.degrees
    )

    observation_distance_km = float(
        topocentric_distance.km
    )

    # --------------------------------------------------------
    # C. POSISI GEOSENTRIK BULAN DAN MATAHARI
    # --------------------------------------------------------

    apparent_moon_geocentric = (
        earth
        .at(observation_time_utc)
        .observe(moon)
        .apparent()
    )

    apparent_sun_geocentric = (
        earth
        .at(observation_time_utc)
        .observe(sun)
        .apparent()
    )

    # Vektor dari pusat Bulan menuju Matahari.
    # Pengamat vektor adalah Bulan, sehingga arah ini konsisten
    # dengan posisi fisik Matahari relatif terhadap Bulan.
    moon_to_sun = (
        moon.at(observation_time_utc)
        .observe(sun)
        .apparent()
        .position.au
    )
    # --------------------------------------------------------
    # VEKTOR ARAH MATAHARI DALAM KOORDINAT TAMPILAN
    # --------------------------------------------------------

    # Arah dari pengamat menuju Bulan.
    observer_to_moon = np.asarray(
        apparent_moon.position.au,
        dtype=float
    )

    observer_to_moon /= np.linalg.norm(
        observer_to_moon
    )

    # Arah dari Bulan menuju pengamat.
    toward_observer = -observer_to_moon

    # Kutub utara langit sejati pada tanggal pengamatan.
    # rotation_at() mengubah koordinat ICRF ke true-equator-of-date;
    # baris ketiga adalah arah +Z kerangka tersebut dalam koordinat ICRF.
    celestial_north = np.asarray(
        true_equator_and_equinox_of_date.rotation_at(
            observation_time_utc
        )[2, :],
        dtype=float
    )
    celestial_north /= np.linalg.norm(celestial_north)

    # Proyeksi utara langit pada bidang tampilan.
    north_on_sky = (
        celestial_north
        - np.dot(
            celestial_north,
            observer_to_moon
        ) * observer_to_moon
    )

    north_norm = np.linalg.norm(
        north_on_sky
    )

    if north_norm < 1e-12:
        raise ValueError(
            "Cannot determine sky orientation."
        )

    north_on_sky /= north_norm

    # Sumbu X = barat, Y = utara, Z = arah pengamat.
    # Susunan ini membentuk basis tangan kanan untuk Three.js:
    # X cross Y = Z.
    west_on_sky = np.cross(
        observer_to_moon,
        north_on_sky
    )

    west_norm = np.linalg.norm(west_on_sky)
    if west_norm < 1e-12:
        raise ValueError(
            "Cannot determine sky east-west orientation."
        )

    west_on_sky /= west_norm

    # Arah Bulan menuju Matahari dalam kerangka tampilan lokal.
    sun_direction = np.array([
        np.dot(moon_to_sun, west_on_sky),
        np.dot(moon_to_sun, north_on_sky),
        np.dot(moon_to_sun, toward_observer)
    ], dtype=float)

    sun_direction_norm = np.linalg.norm(sun_direction)
    if sun_direction_norm < 1e-12:
        raise ValueError(
            "Cannot determine Sun direction from the Moon."
        )

    sun_direction /= sun_direction_norm

    # --------------------------------------------------------
    # GEOMETRI SUN–EARTH–MOON UNTUK VISUALISASI TERPISAH
    # --------------------------------------------------------
    # Gunakan posisi geometrik pada epoch yang sama dalam kerangka ICRF.
    # Ini menjaga vektor Earth->Sun dan Earth->Moon konsisten secara spasial.
    # Vektor apparent dari observer tidak dipakai untuk geometri 3D simultan.
    earth_position = np.asarray(
        earth.at(observation_time_utc).position.au, dtype=float
    )
    moon_position = np.asarray(
        moon.at(observation_time_utc).position.au, dtype=float
    )
    sun_position = np.asarray(
        sun.at(observation_time_utc).position.au, dtype=float
    )

    earth_to_moon_au = moon_position - earth_position
    earth_to_sun_au = sun_position - earth_position

    earth_moon_distance_km = float(
        np.linalg.norm(earth_to_moon_au) * 149597870.7
    )
    earth_sun_distance_km = float(
        np.linalg.norm(earth_to_sun_au) * 149597870.7
    )

    # Arah Matahari dari posisi Bulan untuk pencahayaan geometri.
    moon_to_sun_vector = sun_position - moon_position

    # --------------------------------------------------------
    # D. SUDUT FASE ASTRONOMI
    # --------------------------------------------------------

    # Sudut fase dilihat dari lokasi pengamat Bandung.
    # Skyfield menghitung sudut Sun-Moon-observer secara langsung.
    phase_angle_degrees = float(
        apparent_moon.phase_angle(sun).degrees
    )

    # --------------------------------------------------------
    # E. ILUMINASI ASTRONOMI
    # --------------------------------------------------------

    illumination_percent = float(
        apparent_moon.fraction_illuminated(sun) * 100
    )

    illumination_percent = float(
        np.clip(illumination_percent, 0, 100)
    )

    # --------------------------------------------------------
    # F. ELONGASI EKLIPTIKA
    # --------------------------------------------------------

    moon_latitude_ecliptic, moon_longitude_ecliptic, _ = (
        apparent_moon_geocentric.ecliptic_latlon()
    )

    sun_latitude_ecliptic, sun_longitude_ecliptic, _ = (
        apparent_sun_geocentric.ecliptic_latlon()
    )

    elongation_degrees = float(
        (
            moon_longitude_ecliptic.degrees
            - sun_longitude_ecliptic.degrees
        ) % 360
    )

    phase_name = get_phase_name(
        elongation_degrees
    )

    # --------------------------------------------------------
    # G. STATUS HORIZON
    # --------------------------------------------------------

    above_horizon = (
        altitude_degrees > 0
    )

    # --------------------------------------------------------
    # H. HASIL PERHITUNGAN
    # --------------------------------------------------------

    return {

        "utc_datetime": (
            utc_datetime.isoformat()
        ),

        "latitude": latitude,

        "longitude": longitude,

        "altitude": altitude_degrees,

        "azimuth": azimuth_degrees,

        "distance_km": (
            observation_distance_km
        ),

        "above_horizon": (
            above_horizon
        ),

        "illumination_percent": (
            illumination_percent
        ),

        "phase_angle_degrees": (
            phase_angle_degrees
        ),

        "elongation_degrees": (
            elongation_degrees
        ),

        "phase_name": phase_name,
        
        "sun_direction": [
            float(value) for value in sun_direction
        ],

        "solar_system": {
            "coordinate_frame": "ICRF",
            "position_type": "geometric simultaneous positions",
            "earth_to_moon_au": [float(v) for v in earth_to_moon_au],
            "earth_to_sun_au": [float(v) for v in earth_to_sun_au],
            "moon_to_sun_au": [float(v) for v in moon_to_sun_vector],
            "earth_moon_distance_km": earth_moon_distance_km,
            "earth_sun_distance_km": earth_sun_distance_km,
        },

    }


# ============================================================
# 11. PENGUJIAN MANDIRI
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("MOON PHASE ANALYZER - LUNAR CORE TEST")
    print("=" * 55)

    print("\n[1] MEMUAT DATASET")

    dataset = load_dataset()

    print(
        "Jumlah data:",
        len(dataset)
    )

    print(
        "Tanggal awal:",
        dataset["Tanggal (00:00 TDB)"].min()
    )

    print(
        "Tanggal akhir:",
        dataset["Tanggal (00:00 TDB)"].max()
    )

    print("\n[2] MEMUAT MODEL ML")

    models, metadata = load_models()

    print(
        "Model berhasil dimuat:",
        list(models.keys())
    )

    print("\n[3] PREDIKSI MACHINE LEARNING")

    prediction = predict_moon(
        "2026-12-12"
    )

    print(prediction)

    print("\n[4] PERHITUNGAN ASTRONOMI BANDUNG")

    observation = calculate_lunar_observation(
        "2026-12-12",
        "20:00",
        OBSERVATION_LATITUDE,
        OBSERVATION_LONGITUDE,
        OBSERVATION_TIMEZONE
    )

    for key, value in observation.items():

        print(
            f"{key}: {value}"
        )

    print("\n" + "=" * 55)
    print("PENGUJIAN SELESAI")
    print("=" * 55)
