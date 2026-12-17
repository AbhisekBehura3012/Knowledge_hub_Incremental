"""Authentication endpoints for login, customer registration, and current user."""

from fastapi import APIRouter, Depends, HTTPException, status

from src.backend.deps import create_access_token, get_backend_state, get_current_user
from src.backend.schemas import LoginRequest, RegisterRequest, TokenResponse, UserInfo
from src.database import authenticate_user, register_customer

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, backend: dict = Depends(get_backend_state)):
    res = authenticate_user(payload.username, payload.password, db_path=backend["db_path"])
    if res.get("status") != "ok":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=res.get("message", "Invalid credentials."))
    user = res["user"]
    token = create_access_token(user)
    return TokenResponse(access_token=token, user=UserInfo(**user))


@router.post("/register", response_model=UserInfo, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, backend: dict = Depends(get_backend_state)):
    res = register_customer(
        payload.username,
        payload.password,
        customer_id=payload.customer_id,
        db_path=backend["db_path"],
    )
    if res.get("status") != "ok":
        msg = res.get("message", "Registration failed.")
        code = status.HTTP_409_CONFLICT if "already registered" in msg.lower() else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=msg)
    return UserInfo(username=res["username"], role=res["role"], customer_id=res["customer_id"])


@router.get("/me", response_model=UserInfo)
def me(current_user: UserInfo = Depends(get_current_user)):
    return current_user
