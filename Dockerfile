# The environment of the artifact in a container.
#   docker build -t blindbydesign .
#   docker run --rm --network none blindbydesign                                   # level 1, without internet access
#   docker run --rm --network none blindbydesign make reproduce-all                # level 2 and all other numbers
#   docker run --rm -v "$PWD/runs:/artifact/runs" blindbydesign make experiment    # keep the results of training
FROM python:3.10-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*
WORKDIR /artifact
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY . .
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["make", "quick"]
