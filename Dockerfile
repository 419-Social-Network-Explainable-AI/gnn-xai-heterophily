FROM python:3.8-slim

WORKDIR /app

COPY  requirements/legacy.lock.txt .

RUN pip install --upgrade pip wheel

RUN pip install --no-cache-dir -r legacy.lock.txt \
    --find-links https://data.pyg.org/whl/torch-1.10.0+cpu.html \
    --extra-index-url https://download.pytorch.org/whl/cpu

CMD ["bash"]