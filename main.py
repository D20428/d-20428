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


def find_dataset(base_name: str) -> Path | None:
    """저장소 루트나 하위 폴더에서 .csv 또는 .xlsx 데이터 파일을 찾습니다."""
    search_dirs = [Path("."), Path("data"), Path("datasets")]
    extensions = [".csv", ".xlsx"]
    for folder in search_dirs:
        for ext in extensions:
            candidate = folder / f"{base_name}{ext}"
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


@st.cache_data
def load_dataset(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".xlsx":
        xls = pd.ExcelFile(path)
        sheet_name = path.stem if path.stem in xls.sheet_names else xls.sheet_names[0]
        return pd.read_excel(xls, sheet_name=sheet_name)
    raise ValueError(f"지원하지 않는 파일 형식입니다: {path.suffix}")


def validate_columns(df: pd.DataFrame, label: str) -> None:
    missing = [col for col in FEATURE_COLS + [TARGET_COL] if col not in df.columns]
    if missing:
        raise ValueError(f"{label}에 필요한 열이 없습니다: {', '.join(missing)}")


@st.cache_resource
def fit_regression_model(train_df: pd.DataFrame):
    """훈련 데이터 기준으로 StandardScaler와 다중선형회귀 모델을 학습합니다."""
    clean = train_df[FEATURE_COLS + [TARGET_COL]].dropna().copy()
    X_train = clean[FEATURE_COLS]
    y_train = clean[TARGET_COL].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    train_pred = model.predict(X_train_scaled)
    train_metrics = {
        "n": len(clean),
        "r2": float(r2_score(y_train, train_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_train, train_pred))),
        "mae": float(mean_absolute_error(y_train, train_pred)),
        "mean_y": float(np.mean(y_train)),
    }
    return scaler, model, train_metrics


def evaluate_test_set(test_df: pd.DataFrame, scaler: StandardScaler, model: LinearRegression):
    clean = test_df[FEATURE_COLS + [TARGET_COL]].dropna().copy()
    X_test_scaled = scaler.transform(clean[FEATURE_COLS])
    y_test = clean[TARGET_COL].to_numpy(dtype=float)
    y_pred = model.predict(X_test_scaled)

    pred_df = clean.copy()
    pred_df["예측강도_MPa"] = np.round(y_pred, 2)
    pred_df["오차(실제-예측)"] = np.round(y_test - y_pred, 2)

    test_metrics = {
        "n": len(clean),
        "r2": float(r2_score(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
    }
    return test_metrics, pred_df


def main():
    st.title("🏗️ 콘크리트 압축강도 예측기")
    st.caption("GitHub 저장소 데이터(`concrete_train` · `concrete_test`) 기반 표준화 다중선형회귀 예측 웹앱")

    train_path = find_dataset("concrete_train")
    test_path = find_dataset("concrete_test")

    if train_path is None:
        st.error(
            "`concrete_train.csv` 또는 `concrete_train.xlsx` 파일을 찾을 수 없습니다. "
            "저장소 루트 또는 `data/` 폴더에 파일을 배치해 주세요."
        )
        st.stop()

    try:
        train_df = load_dataset(str(train_path))
        validate_columns(train_df, f"훈련 데이터 ({train_path.name})")

        if test_path is not None:
            test_df = load_dataset(str(test_path))
            validate_columns(test_df, f"테스트 데이터 ({test_path.name})")
        else:
            test_df = None
    except Exception as e:
        st.error(f"데이터 로드 중 오류가 발생했습니다: {e}")
        st.stop()

    scaler, model, train_metrics = fit_regression_model(train_df)

    st.info(
        f"로드된 데이터 — 훈련: `{train_path}` ({train_metrics['n']:,}행) | "
        f"테스트: `{test_path}` ({len(test_df):,}행)"
        if test_df is not None
        else f"로드된 데이터 — 훈련: `{train_path}` ({train_metrics['n']:,}행) | 테스트 파일 미탐지"
    )

    tab_pred, tab_perf, tab_data = st.tabs(
        ["🔮 독립변수 입력 및 강도 예측", "📊 모델 성능 및 회귀계수", "📁 저장소 데이터 보기"]
    )

    # 1. 독립변수 값 입력 -> 압축강도 예측
    with tab_pred:
        st.subheader("독립변수(배합비 및 양생일수) 값 입력")
        input_mode = st.radio(
            "값 입력 방식 선택",
            ["숫자 직접 입력", "슬라이더 조절"],
            horizontal=True,
        )

        col_inputs, col_output = st.columns([1.35, 1.0], gap="large")
        user_inputs = {}

        with col_inputs:
            left_col, right_col = st.columns(2)
            for idx, col_name in enumerate(FEATURE_COLS):
                spec = INPUT_SPECS[col_name]
                target_box = left_col if idx % 2 == 0 else right_col
                with target_box:
                    if isinstance(spec["default"], int):
                        if input_mode == "숫자 직접 입력":
                            user_inputs[col_name] = st.number_input(
                                f"{col_name} ({spec['unit']})",
                                min_value=int(spec["min"]),
                                max_value=int(spec["max"]),
                                value=int(spec["default"]),
                                step=int(spec["step"]),
                            )
                        else:
                            user_inputs[col_name] = st.slider(
                                f"{col_name} ({spec['unit']})",
                                min_value=int(spec["min"]),
                                max_value=int(spec["max"]),
                                value=int(spec["default"]),
                                step=int(spec["step"]),
                            )
                    else:
                        if input_mode == "숫자 직접 입력":
                            user_inputs[col_name] = st.number_input(
                                f"{col_name} ({spec['unit']})",
                                min_value=float(spec["min"]),
                                max_value=float(spec["max"]),
                                value=float(spec["default"]),
                                step=float(spec["step"]),
                            )
                        else:
                            user_inputs[col_name] = st.slider(
                                f"{col_name} ({spec['unit']})",
                                min_value=float(spec["min"]),
                                max_value=float(spec["max"]),
                                value=float(spec["default"]),
                                step=float(spec["step"]),
                            )

        with col_output:
            x_new = pd.DataFrame([user_inputs])[FEATURE_COLS]
            x_new_scaled = scaler.transform(x_new)
            pred_strength = float(model.predict(x_new_scaled)[0])

            binder_total = (
                user_inputs["시멘트"] + user_inputs["고로슬래그"] + user_inputs["플라이애시"]
            )
            wb_ratio = user_inputs["물"] / binder_total if binder_total > 0 else np.nan

            st.markdown("### 예측 결과")
            st.metric(
                label="예측 압축강도",
                value=f"{pred_strength:.2f} MPa",
                delta=f"훈련 평균 대비 {pred_strength - train_metrics['mean_y']:+.2f} MPa",
            )

            m1, m2 = st.columns(2)
            m1.metric("결합재 합계", f"{binder_total:.1f} kg/m³")
            m2.metric("물결합재비 (W/B)", f"{wb_ratio:.2f}" if np.isfinite(wb_ratio) else "-")

    # 2. 모델 성능 및 표준화 회귀계수
    with tab_perf:
        st.subheader("회귀 성능 지표")
        if test_df is not None:
            test_metrics, pred_table = evaluate_test_set(test_df, scaler, model)
            c1, c2, c3 = st.columns(3)
            c1.metric("테스트 R²", f"{test_metrics['r2']:.4f}", delta=f"훈련 R²: {train_metrics['r2']:.4f}")
            c2.metric(
                "테스트 RMSE",
                f"{test_metrics['rmse']:.2f} MPa",
                delta=f"훈련 RMSE: {train_metrics['rmse']:.2f} MPa",
                delta_color="inverse",
            )
            c3.metric(
                "테스트 MAE",
                f"{test_metrics['mae']:.2f} MPa",
                delta=f"훈련 MAE: {train_metrics['mae']:.2f} MPa",
                delta_color="inverse",
            )
        else:
            pred_table = None
            c1, c2, c3 = st.columns(3)
            c1.metric("훈련 R²", f"{train_metrics['r2']:.4f}")
            c2.metric("훈련 RMSE", f"{train_metrics['rmse']:.2f} MPa")
            c3.metric("훈련 MAE", f"{train_metrics['mae']:.2f} MPa")

        st.divider()
        st.subheader("표준화 회귀계수 (1σ 증가 시 예측 강도 변화량, MPa)")
        st.write(f"절편(Intercept): **`{model.intercept_:.2f} MPa`**")

        coef_df = pd.DataFrame(
            {
                "독립변수": FEATURE_COLS,
                "표준화_회귀계수": np.round(model.coef_, 4),
                "절대값": np.round(np.abs(model.coef_), 4),
            }
        ).sort_values(by="절대값", ascending=False)

        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.bar_chart(coef_df.set_index("독립변수")["표준화_회귀계수"], height=280)

        if pred_table is not None:
            st.divider()
            st.subheader("테스트 세트 예측 결과 미리보기 (상위 20행)")
            st.dataframe(pred_table.head(20), use_container_width=True, hide_index=True)

    # 3. 저장소 데이터 확인
    with tab_data:
        st.subheader("훈련 데이터 미리보기")
        st.dataframe(train_df.head(15), use_container_width=True, hide_index=True)
        if test_df is not None:
            st.subheader("테스트 데이터 미리보기")
            st.dataframe(test_df.head(15), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
