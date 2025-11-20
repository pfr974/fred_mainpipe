FROM python:3.10-slim

WORKDIR /app

# Install system build dependencies AND xml libraries
# Required for fasttext wheel building and trafilatura execution
RUN apt-get update && apt-get install -y \
    build-essential \
    wget \
    libxml2-dev \
    libxslt-dev \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# fastext model from official website + dataset from s3
RUN wget -O lid.176.bin https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin && \
    wget https://s3.us-east-1.amazonaws.com/mainpipe.maincode.com/mainpipe_data_v1.jsonl

# copy application code to have a output saved
COPY mainpipe/ /app/mainpipe/
COPY run.py .

ENTRYPOINT ["python", "run.py"]