"""EngineSense — Interactive Engine Health Monitoring & RUL Prediction Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components import inject_custom_css
from app.data_service import get_app_configs, load_cached_final_model
from app.views import (
    batch_prediction,
    engine_analysis,
    fleet_overview,
    methodology,
    model_evaluation,
    sensor_analytics,
)

PAGES = [
    "Fleet Overview",
    "Individual Engine Analysis",
    "Sensor Analytics",
    "Model Evaluation",
    "Batch Prediction",
    "Methodology & Project Info",
]


def main() -> None:
    st.set_page_config(
        page_title="EngineSense — RUL & Condition Monitoring",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    _, model_cfg = get_app_configs(PROJECT_ROOT)
    _, model_meta, model_err = load_cached_final_model(root_str=str(PROJECT_ROOT))

    with st.sidebar:
        st.markdown("## EngineSense")
        st.caption("Engine Health Monitoring & RUL Prediction")
        st.markdown("---")
        selected_page = st.radio("Navigation", options=PAGES, index=0)
        st.markdown("---")
        if model_err or model_meta is None:
            st.warning("Final model artifact missing. Report-only views remain active.")
        else:
            st.caption(
                f"**Artifact:** `{model_meta['selected_experiment_name']}`\n\n"
                f"**Version:** `v{model_meta['artifact_format_version']}` | "
                f"**Features:** `{model_meta['feature_configuration']['n_features']}`"
            )
        st.caption("Academic prototype on NASA C-MAPSS FD001 simulated data.")

    if selected_page == "Fleet Overview":
        fleet_overview.render(model_cfg)
    elif selected_page == "Individual Engine Analysis":
        engine_analysis.render(model_cfg)
    elif selected_page == "Sensor Analytics":
        sensor_analytics.render()
    elif selected_page == "Model Evaluation":
        model_evaluation.render()
    elif selected_page == "Batch Prediction":
        batch_prediction.render(model_cfg)
    else:
        methodology.render()


if __name__ == "__main__":
    main()
