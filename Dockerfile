FROM apache/airflow:3.4.1

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

USER airflow
RUN pip install --no-cache-dir \
    scikit-learn \
    pandas \
    numpy \
    joblib \
    lightgbm \
    xgboost \
    matplotlib \
    seaborn
