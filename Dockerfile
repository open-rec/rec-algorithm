ARG SPARK_IMAGE=openrec/spark:4.0.4
ARG TRAINING_BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.9-cudnn9-runtime
ARG TRAINING_DEVICE=cuda
FROM ${TRAINING_BASE_IMAGE} AS training-cuda
ARG TRAINING_PIP_INDEX_URL=https://pypi.org/simple
COPY requirements-training.txt /tmp/requirements-training.txt
RUN python -m pip install --no-cache-dir --index-url ${TRAINING_PIP_INDEX_URL} \
    -r /tmp/requirements-training.txt

# Spark currently ships Python 3.10. Keep training packages out of its interpreter.
FROM ${SPARK_IMAGE} AS training-cpu
USER root
ARG TRAINING_PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_CPU_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements-training.txt /tmp/requirements-training.txt
RUN python3 -m venv --without-pip /opt/conda \
    && libs="$(/opt/conda/bin/python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')" \
    && python3 -m pip install --no-cache-dir --target "$libs" --index-url "$TRAINING_PIP_INDEX_URL" \
       --extra-index-url "$TORCH_CPU_INDEX" torch==2.10.0+cpu -r /tmp/requirements-training.txt \
    && /opt/conda/bin/python -c 'import torch, lightgbm, pandas, sklearn; assert torch.version.cuda is None'

FROM training-${TRAINING_DEVICE} AS training
FROM ${SPARK_IMAGE}

USER root
# Keep Spark's driver/executor Python unchanged. The Spark job starts its
# CPU trainer with this independent interpreter on the offline driver host.
COPY --from=training /opt/conda /opt/conda
ENV RANK_TRAINING_PYTHON=/opt/conda/bin/python \
    RANK_TRAINING_THREADS=2 \
    OPENREC_MODEL_HOME=/models
WORKDIR /opt/openrec
COPY algorithm ./algorithm
COPY spark ./spark
COPY tool ./tool
RUN python3 -c "import shutil; shutil.make_archive('/tmp/rec-algorithm', 'zip', root_dir='/opt/openrec', base_dir='.')" \
    && mv /tmp/rec-algorithm.zip /opt/openrec/rec-algorithm.zip \
    && chmod -R a+rX /opt/openrec

USER spark
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["python3", "-m", "spark.runner"]
