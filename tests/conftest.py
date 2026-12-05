import pytest

from app.config import settings


@pytest.fixture
def auth_headers():
    if settings.API_KEY:
        return {"Authorization": f"Bearer {settings.API_KEY}"}
    return {}
