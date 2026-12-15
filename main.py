from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="콘크리트 압축강도 예측기",
    page_icon="🏗️",
    layout="wide",
)

FEATURE_COLS = [
    "시멘트",
    "고로슬래그",
    "플라이애시",
    "물",
    "고성능감수제",
    "굵은골재",
    "잔골재",
    "양생일수",
]
TARGET_COL = "압축강도_MPa"

INPUT_SPECS = {
    "시멘트": {"min": 100.0, "max": 550.0, "default": 280.0, "step": 1.0, "unit": "kg/m³"},
    "고로슬래그": {"min": 0.0, "max": 360.0, "default": 70.0, "step": 1.0, "unit": "kg/m³"},
    "플라이애시": {"min": 0.0, "max": 200.0, "default": 55.0, "step": 1.0, "unit": "kg/m³"},
    "물": {"min": 120.0, "max": 250.0, "default": 182.0, "step": 0.5, "unit": "kg/m³"},
    "고성능감수제": {"min": 0.0, "max": 35.0, "default": 6.0, "step": 0.1, "unit": "kg/m³"},
    "굵은골재": {"min": 800.0, "max": 1150.0, "default": 973.0, "step": 1.0, "unit": "kg/m³"},
    "잔골재": {"min": 590.0, "max": 1000.0, "default": 774.0, "step": 1.0, "unit": "kg/m³"},
    "양생일수": {"min": 1, "max": 365, "default": 28, "step": 1, "unit": "일"},
}


def find_file(filename: str) -> Path | None:
    for candidate in (Path(filename), Path("data") / filename, Path("datasets") / filename):
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


@st.cache_data
def read_csv_file(source: str | bytes) -> pd.DataFrame:
    if isinstance(source, bytes):
        return pd.read_csv(BytesIO(source))
    return pd.read_csv(source)


def check_columns(df: pd.DataFrame, label: str) -> None:
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"{label}에 필요한 열이 없습니다: {', '.join(missing)}")


@st.cache_resource
def fit_model(train_df: pd.DataFrame):
    clean = train_df[FEATURE_COLS + [TARGET_COL]].dropna().copy()
    X_train = clean[FEATURE_COLS]
    y_train = clean[TARGET_COL].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_scaled, y_train)

    pred_train = model.predict(X_scaled)
    metrics = {
        "n": len(clean),
        "r2": r2_score(y_train, pred_train),
        "rmse": float(np.sqrt(mean_squared_error(y_train, pred_train))),
        "mae": float(mean_absolute_error(y_train, pred_train)),
        "mean_y": float(np.mean(y_train)),
    }
    return scaler, model, metrics


def eval_test(test_df: pd.DataFrame, scaler: StandardScaler, model: LinearRegression):
    clean = test_df[FEATURE_COLS + [TARGET_COL]].dropna().copy()
    X_scaled = scaler.transform(clean[FEATURE_COLS])
    y_test = clean[TARGET_COL].to_numpy(dtype=float)
    y_pred = model.predict(X_scaled)

    out = clean.copy()
    out["예측강도_MPa"] = np.round(y_pred, 2)
    out["오차(실제-예측)"] = np.round(y_test - y_pred, 2)

    metrics = {
        "n": len(clean),
        "r2": r2_score(y_test, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }
    return metrics, out


def main():
    st.title("🏗️ 콘크리트 압축강도 예측 웹앱")
    st.caption("표준화(`StandardScaler`) + 다중선형회귀(`LinearRegression`) 기반 예측기")

    st.sidebar.header("데이터 파일")
    train_up = st.sidebar.file_uploader("훈련 데이터 (`concrete_train.csv`)", type=["csv"])
    test_up = st.sidebar.file_uploader("테스트 데이터 (`concrete_test.csv`)", type=["csv"])

    default_train = find_file("concrete_train.csv")
    default_test = find_file("concrete_test.csv")

    try:
        if train_up is not None:
            train_df = read_csv_file(train_up.getvalue())
            train_info = f"업로드: {train_up.name}"
        elif default_train is not None:
            train_df = read_csv_file(str(default_train))
            train_info = f"파일: {default_train}"
        else:
            train_df = None
            train_info = None

        if test_up is not None:
            test_df = read_csv_file(test_up.getvalue())
            test_info = f"업로드: {test_up.name}"
        elif default_test is not None:
            test_df = read_csv_file(str(default_test))
            test_info = f"파일: {default_test}"
        else:
            test_df = None
            test_info = None

        if train_df is None:
            st.info("사이드바에서 **`concrete_train.csv`**를 업로드하거나 저장소에 넣어줘.")
            st.stop()

        check_columns(train_df, "훈련 데이터")
        if test_df is not None:
            check_columns(test_df, "테스트 데이터")

    except Exception as e:
        st.error(f"데이터 오류: {e}")
        st.stop()

    st.sidebar.success(f"훈련: {train_info}")
    if test_info:
        st.sidebar.success(f"테스트: {test_info}")
    else:
        st.sidebar.warning("테스트 데이터 미입력 (예측·훈련 지표만 표시)")

    scaler, model, tr_metrics = fit_model(train_df)

    tab1, tab2, tab3 = st.tabs(["🔮 강도 예측", "📊 성능 및 회귀계수", "📁 데이터 확인"])

    with tab1:
        st.subheader("배합 조건 및 양생일수 입력")
        left, right = st.columns([1.35, 1.0], gap="large")
        inputs = {}

        with left:
            c1, c2 = st.columns(2)
            for i, col in enumerate(FEATURE_COLS):
                spec = INPUT_SPECS[col]
                box = c1 if i % 2 == 0 else c2
                with box:
                    if isinstance(spec["default"], int):
                        inputs[col] = st.slider(
                            f"{col} ({spec['unit']})",
                            min_value=int(spec["min"]),
                            max_value=int(spec["max"]),
                            value=int(spec["default"]),
                            step=int(spec["step"]),
                        )
                    else:
                        inputs[col] = st.slider(
                            f"{col} ({spec['unit']})",
                            min_value=float(spec["min"]),
                            max_value=float(spec["max"]),
                            value=float(spec["default"]),
                            step=float(spec["step"]),
                        )

        with right:
            x_in = pd.DataFrame([inputs])[FEATURE_COLS]
            x_in_scaled = scaler.transform(x_in)
            pred_mpa = float(model.predict(x_in_scaled)[0])

            binder = inputs["시멘트"] + inputs["고로슬래그"] + inputs["플라이애시"]
            wb = inputs["물"] / binder if binder > 0 else np.nan

            st.markdown("### 예측 압축강도")
            st.metric(
                label="예측값",
                value=f"{pred_mpa:.2f} MPa",
                delta=f"훈련 평균 대비 {pred_mpa - tr_metrics['mean_y']:+.2f} MPa",
            )

            m1, m2 = st.columns(2)
            m1.metric("결합재 합계", f"{binder:.1f} kg/m³")
            m2.metric("물결합재비 (W/B)", f"{wb:.2f}" if np.isfinite(wb) else "-")

    with tab2:
        st.subheader("평가 지표")
        if test_df is not None:
            te_metrics, pred_table = eval_test(test_df, scaler, model)
            k1, k2, k3 = st.columns(3)
            k1.metric("테스트 R²", f"{te_metrics['r2']:.4f}", delta=f"훈련: {tr_metrics['r2']:.4f}")
            k2.metric(
                "테스트 RMSE",
                f"{te_metrics['rmse']:.2f} MPa",
                delta=f"훈련: {tr_metrics['rmse']:.2f} MPa",
                delta_color="inverse",
            )
            k3.metric(
                "테스트 MAE",
                f"{te_metrics['mae']:.2f} MPa",
                delta=f"훈련: {tr_metrics['mae']:.2f} MPa",
                delta_color="inverse",
            )
        else:
            pred_table = None
            k1, k2, k3 = st.columns(3)
            k1.metric("훈련 R²", f"{tr_metrics['r2']:.4f}")
            k2.metric("훈련 RMSE", f"{tr_metrics['rmse']:.2f} MPa")
            k3.metric("훈련 MAE", f"{tr_metrics['mae']:.2f} MPa")

        st.divider()
        st.subheader("표준화 회귀계수")
        st.write(f"절편(Intercept): **`{model.intercept_:.2f} MPa`** (1σ 증가당 변화량)")

        coef_df = pd.DataFrame(
            {
                "변수": FEATURE_COLS,
                "표준화_계수": np.round(model.coef_, 4),
                "절대값": np.round(np.abs(model.coef_), 4),
            }
        ).sort_values("절대값", ascending=False)

        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.bar_chart(coef_df.set_index("변수")["표준화_계수"], height=280)

        if pred_table is not None:
            st.divider()
            st.subheader("테스트 예측 결과 (상위 20행)")
            st.dataframe(pred_table.head(20), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("데이터 미리보기")
        st.write(f"**훈련 데이터:** {len(train_df):,}행 × {train_df.shape[1]}열")
        st.dataframe(train_df.head(15), use_container_width=True, hide_index=True)
        if test_df is not None:
            st.write(f"**테스트 데이터:** {len(test_df):,}행 × {test_df.shape[1]}열")
            st.dataframe(test_df.head(15), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
