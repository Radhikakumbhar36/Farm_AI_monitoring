# Minimal Celery worker placeholder
from celery import Celery

app = Celery('agents', broker='redis://localhost:6379/0')

@app.task
def ping():
    return 'pong'
