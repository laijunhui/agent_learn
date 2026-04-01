from fastapi import APIRouter, HTTPException, Depends
from typing import List

from app.schemas.user import UserCreate, UserUpdate, UserResponse
from app.services.user_service import UserService

router = APIRouter()


def get_user_service() -> UserService:
    return UserService()


@router.post("/", response_model=UserResponse, status_code=201)
def create_user(
    user_in: UserCreate,
    service: UserService = Depends(get_user_service),
):
    """创建用户"""
    return service.create_user(user_in)


@router.get("/{user_id}", response_model=UserResponse)
def get_user(
    user_id: int,
    service: UserService = Depends(get_user_service),
):
    """获取用户"""
    user = service.get_user(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.get("/", response_model=List[UserResponse])
def list_users(
    skip: int = 0,
    limit: int = 100,
    service: UserService = Depends(get_user_service),
):
    """获取用户列表"""
    return service.list_users(skip=skip, limit=limit)


@router.put("/{user_id}", response_model=UserResponse)
def update_user(
    user_id: int,
    user_in: UserUpdate,
    service: UserService = Depends(get_user_service),
):
    """更新用户"""
    user = service.update_user(user_id, user_in)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@router.delete("/{user_id}", status_code=204)
def delete_user(
    user_id: int,
    service: UserService = Depends(get_user_service),
):
    """删除用户"""
    if not service.delete_user(user_id):
        raise HTTPException(status_code=404, detail="User not found")
