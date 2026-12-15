
import streamlit as st
from moon_component import moon_component
import lunar_core

from pathlib import Path
from datetime import date, datetime
from zoneinfo import ZoneInfo
import base64


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VIDENICHI | Moon Phase",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# PROJECT PATH
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"
MOON_TEXTURE = ASSET_DIR / "moon_texture.jpg.jpeg"


# ==========================================
# FIXED OBSERVATION LOCATION
# ==========================================

# Lokasi pengamatan hanya Bandung.
# Tidak ada pilihan lokasi atau GPS.

LATITUDE = lunar_core.OBSERVATION_LATITUDE
LONGITUDE = lunar_core.OBSERVATION_LONGITUDE
TIMEZONE_NAME = lunar_core.OBSERVATION_TIMEZONE


# ==========================================
# APPLICATION STYLE
# ==========================================

st.markdown(
    """
    <style>
    #MainMenu, footer, header { visibility: hidden; }
    .stApp { background: #f4f0e8; color: #202326; }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }
    iframe { border: none !important; }
    [data-testid="stDataFrame"] {
        background: #fffdf8;
        border: 1px solid #ded8ce;
        border-radius: 12px;
    }
    div[data-testid="stAlert"] { border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================
# LOAD SHARED CORE
# ==========================================

try:

    df = lunar_core.load_dataset()

    models, metadata = lunar_core.load_models()

except Exception as error:

    st.error(
        f"Failed to load Moon Phase Analyzer: {error}"
    )

    st.stop()


# ==========================================
# INITIAL OBSERVATION SETTINGS
# ==========================================

local_timezone = ZoneInfo(TIMEZONE_NAME)

if "moon_realtime_mode" not in st.session_state:
    st.session_state.moon_realtime_mode = True

if "moon_selected_date" not in st.session_state:
    st.session_state.moon_selected_date = datetime.now(local_timezone).date()

if "moon_selected_hour" not in st.session_state:
    st.session_state.moon_selected_hour = datetime.now(local_timezone).hour

if "moon_selected_minute" not in st.session_state:
    st.session_state.moon_selected_minute = datetime.now(local_timezone).minute

# In real-time mode, use the current Asia/Jakarta time on each rerun.
if st.session_state.moon_realtime_mode:
    current_local_time = datetime.now(local_timezone)
    st.session_state.moon_selected_date = current_local_time.date()
    st.session_state.moon_selected_hour = current_local_time.hour
    st.session_state.moon_selected_minute = current_local_time.minute

selected_date = st.session_state.moon_selected_date
selected_hour = st.session_state.moon_selected_hour
selected_minute = st.session_state.moon_selected_minute
realtime_mode = st.session_state.moon_realtime_mode


# ==========================================
# INITIAL DATA PAYLOAD
# ==========================================

data_payload = {

    "date": selected_date.strftime("%Y-%m-%d"),

    "observation_hour": selected_hour,

    "observation_minute": selected_minute,

    "realtime_mode": realtime_mode,

    "phase": "Unknown",

}


# ==========================================
# DATASET LOOKUP
# ==========================================

selected_data = df[
    df["Tanggal (00:00 TDB)"].dt.date == selected_date
]


if not selected_data.empty:

    row = selected_data.iloc[0]

    data_payload.update({

        "illumination": float(
            row["Iluminasi (%)"]
        ),

        "distance": float(
            row["Jarak Bulan (km)"]
        ),

        "phase_angle": float(
            row["Sudut fase Bulan (derajat)"]
        ),

        "dataset_phase": str(
            row["Fase Bulan"]
        ),

        "dataset_illumination": float(
            row["Iluminasi (%)"]
        ),

        "dataset_distance": float(
            row["Jarak Bulan (km)"]
        ),

    })

    dataset_status = (
        "Astronomical dataset record found."
    )

else:

    dataset_status = (
        "No matching date in the Excel dataset. "
        "Astronomical calculations and "
        "Machine Learning predictions remain available."
    )


# ==========================================
# ASTRONOMICAL DATA ARCHIVE PAYLOAD
# ==========================================

# Kirim seluruh baris dataset Excel ke komponen HTML agar tabel arsip
# ditampilkan langsung di index.html, bukan sebagai elemen Streamlit.
archive_records = []
for _, archive_row in df.iterrows():
    archive_date = archive_row["Tanggal (00:00 TDB)"]
    if hasattr(archive_date, "strftime"):
        archive_date = archive_date.strftime("%Y-%m-%d")
    else:
        archive_date = str(archive_date)

    archive_records.append({
        "date": archive_date,
        "phase_angle": float(archive_row["Sudut fase Bulan (derajat)"]),
        "illumination": float(archive_row["Iluminasi (%)"]),
        "phase": str(archive_row["Fase Bulan"]),
        "distance": float(archive_row["Jarak Bulan (km)"]),
    })

data_payload["archive_records"] = archive_records
data_payload["archive_count"] = len(archive_records)


# ==========================================
# ASTRONOMICAL OBSERVATION CALCULATION
# ==========================================

observation_time = (
    f"{selected_hour:02d}:{selected_minute:02d}"
)

lunar_observation = None

astronomy_status = ""

try:

    lunar_observation = (
        lunar_core.calculate_lunar_observation(

            observation_date=selected_date.isoformat(),

            observation_time=observation_time,

            latitude=LATITUDE,

            longitude=LONGITUDE,

            timezone_name=TIMEZONE_NAME

        )
    )

    # --------------------------------------
    # ACTUAL ASTRONOMICAL PHASE
    # --------------------------------------

    # Nama fase berasal dari perhitungan
    # posisi Bulan dan Matahari oleh Skyfield.
    # Tidak bergantung pada ketersediaan dataset.

    data_payload.update({

        "phase": lunar_observation[
            "phase_name"
        ],

        "astronomical_illumination": float(
            lunar_observation[
                "illumination_percent"
            ]
        ),

        "astronomical_phase_angle": float(
            lunar_observation[
                "phase_angle_degrees"
            ]
        ),

        "observation_distance": float(
            lunar_observation[
                "distance_km"
            ]
        ),

        "altitude": float(
            lunar_observation[
                "altitude"
            ]
        ),

        "azimuth": float(
            lunar_observation[
                "azimuth"
            ]
        ),

        "is_above_horizon": bool(
            lunar_observation[
                "above_horizon"
            ]
        ),

        "observation_utc": lunar_observation[
            "utc_datetime"
        ],

        "elongation_degrees": float(
            lunar_observation[
                "elongation_degrees"
            ]
        ),
        "sun_direction": lunar_observation["sun_direction"],
        "solar_system": lunar_observation["solar_system"],

    })

    astronomy_status = (
        "Astronomical observation calculated successfully."
    )

except Exception as error:

    astronomy_status = (
        f"Astronomical calculation error: {error}"
    )

    data_payload["astronomy_error"] = str(error)

    # Jika perhitungan astronomi gagal,
    # gunakan fase dataset jika tersedia.

    if "dataset_phase" in data_payload:

        data_payload["phase"] = (
            data_payload["dataset_phase"]
        )


# ==========================================
# MACHINE LEARNING PREDICTION
# ==========================================

prediction = None

ml_status = ""

try:

    prediction = lunar_core.predict_moon(
        selected_date
    )

    data_payload.update({

        "predicted_illumination": float(
            prediction["predicted_illumination"]
        ),

        "predicted_distance": float(
            prediction["predicted_distance"]
        ),

        "predicted_phase": str(
            prediction["predicted_phase"]
        ),

        "phase_probabilities": {
            str(label): float(probability)
            for label, probability in prediction.get(
                "phase_probabilities", {}
            ).items()
        },

    })

    ml_status = (
        "Three Machine Learning models processed successfully."
    )

except Exception as error:

    ml_status = (
        f"Prediction error: {error}"
    )


# ==========================================
# DATA STATUS
# ==========================================

data_payload.update({

    "date": selected_date.strftime("%Y-%m-%d"),

    "observation_hour": selected_hour,

    "observation_minute": selected_minute,

    "realtime_mode": realtime_mode,

    "dataset_status": dataset_status,

    "astronomy_status": astronomy_status,

    "ml_status": ml_status,

})


# ==========================================
# LOAD MOON TEXTURE
# ==========================================

@st.cache_data(show_spinner=False)
def load_moon_texture(texture_path, modified_time):

    with open(
        texture_path,
        "rb"
    ) as image_file:

        encoded_image = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return (
        "data:image/jpeg;base64,"
        + encoded_image
    )


moon_texture_data = ""

if MOON_TEXTURE.exists():

    try:

        moon_texture_data = load_moon_texture(
            str(MOON_TEXTURE),
            MOON_TEXTURE.stat().st_mtime
        )

    except Exception as error:

        st.warning(
            f"Failed to load Moon texture: {error}"
        )

else:

    st.warning(
        "Moon texture not found. "
        "Check assets/moon_texture.jpg.jpeg"
    )


# Main editorial heading is rendered inside the HTML component.


# ==========================================
# INTERACTIVE MOON COMPONENT
# ==========================================

component_date = moon_component(

    moon_data=data_payload,

    texture_data=moon_texture_data,

    selected_date=selected_date.isoformat(),

    default=None,

    key="moon_phase_component"

)


# ==========================================
# RECEIVE OBSERVATION SETTINGS FROM HTML
# ==========================================

if isinstance(component_date, dict):
    try:
        requested_mode = component_date.get(
            "mode",
            "realtime" if realtime_mode else "manual"
        )

        if requested_mode == "realtime":
            if not st.session_state.moon_realtime_mode:
                st.session_state.moon_realtime_mode = True
                st.rerun()
            # A periodic live_tick reruns this script; current WIB
            # date/time is recalculated at the top of the script.
        else:
            received_date = component_date.get("date", selected_date.isoformat())
            received_hour = int(component_date.get("hour", selected_hour))
            received_minute = int(component_date.get("minute", selected_minute))
            new_date = date.fromisoformat(received_date)

            if not 0 <= received_hour <= 23:
                raise ValueError("Invalid observation hour.")
            if not 0 <= received_minute <= 59:
                raise ValueError("Invalid observation minute.")

            changed = (
                st.session_state.moon_realtime_mode
                or new_date != selected_date
                or received_hour != selected_hour
                or received_minute != selected_minute
            )

            if changed:
                st.session_state.moon_realtime_mode = False
                st.session_state.moon_selected_date = new_date
                st.session_state.moon_selected_hour = received_hour
                st.session_state.moon_selected_minute = received_minute
                st.rerun()

    except (ValueError, TypeError, AttributeError) as error:
        st.warning(f"Invalid observation settings received: {error}")
