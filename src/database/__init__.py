"""Database package."""

from src.database.auth import authenticate_user, ensure_default_staff, register_customer
from src.database.database import get_connection

__all__ = ["get_connection", "authenticate_user", "register_customer", "ensure_default_staff"]
