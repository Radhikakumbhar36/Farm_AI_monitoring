"""
Celery configuration and beat schedules.
"""
from celery import Celery
from celery.schedules import crontab
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize Celery
app = Celery('godhan_ai')

# Load config
app.conf.update(
    broker_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    result_backend=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=30 * 60,  # 30 min
    task_soft_time_limit=25 * 60,  # 25 min
)

# Celery Beat schedules (periodic tasks)
app.conf.beat_schedule = {
    # Daily prediction at 6 AM UTC
    "daily-predict": {
        "task": "agents.tasks.predict_task.daily_batch_predict",
        "schedule": crontab(hour=6, minute=0),
    },
    # Weekly retraining on Monday at 2 AM UTC
    "weekly-retrain": {
        "task": "agents.tasks.predict_task.retrain_models",
        "schedule": crontab(day_of_week=1, hour=2, minute=0),
    },
}

# Auto-discover tasks from modules
app.autodiscover_tasks(['agents.tasks'])
# Ensure Celery imports the task modules on startup (helps on Windows/non-Django setups)
# Normalize imports to a tuple (Celery expects a tuple)
existing_imports = app.conf.get('imports') or ()
imports_list = list(existing_imports)
if 'agents.tasks.predict_task' not in imports_list:
    imports_list.append('agents.tasks.predict_task')
app.conf.imports = tuple(imports_list)


@app.task(bind=True)
def debug_task(self):
    print(f'Request: {self.request!r}')


if __name__ == "__main__":
    app.start()
