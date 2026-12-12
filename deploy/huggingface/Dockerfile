# Hugging Face Space (Docker SDK) for the coach app.
# The Space only holds this Dockerfile and its README.md: the code is cloned from GitHub, the SkillCorner
# open data is downloaded and the models are trained while the image is built, so the app starts at once.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    SHOTVALUE_HOME=/home/user/app \
    PYTHONUNBUFFERED=1

RUN git clone --depth 1 https://github.com/kzamord/Good_Shot_vs_Best_Shot.git /home/user/app
WORKDIR /home/user/app
RUN pip install --no-cache-dir --user -r requirements.txt \
    && pip install --no-cache-dir --user ".[app]"
RUN shotvalue download && shotvalue build

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
