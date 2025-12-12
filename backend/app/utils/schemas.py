from pydantic import BaseModel

class Ping(BaseModel):
    status: str
