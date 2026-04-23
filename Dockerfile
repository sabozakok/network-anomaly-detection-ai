FROM python:3.11-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -r api/requirements.txt

RUN python data/generate_network_data.py && python models/train_model.py

EXPOSE 5001
CMD ["python", "api/app.py"]
