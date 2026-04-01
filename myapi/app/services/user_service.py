from typing import List, Optional
from passlib.context import CryptContext

from app.schemas.user import UserCreate, UserUpdate, UserResponse

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# 内存存储 (生产环境应使用数据库)
_users_db: List[dict] = []


class UserService:
    """用户服务"""

    @staticmethod
    def hash_password(password: str) -> str:
        return pwd_context.hash(password)

    @staticmethod
    def verify_password(plain_password: str, hashed_password: str) -> bool:
        return pwd_context.verify(plain_password, hashed_password)

    def create_user(self, user_in: UserCreate) -> UserResponse:
        user_dict = {
            "id": len(_users_db) + 1,
            "username": user_in.username,
            "email": user_in.email,
            "hashed_password": self.hash_password(user_in.password),
            "is_active": True,
            "is_superuser": False,
        }
        _users_db.append(user_dict)
        return UserResponse(**user_dict)

    def get_user(self, user_id: int) -> Optional[UserResponse]:
        for user in _users_db:
            if user["id"] == user_id:
                return UserResponse(**user)
        return None

    def list_users(self, skip: int = 0, limit: int = 100) -> List[UserResponse]:
        return [UserResponse(**u) for u in _users_db[skip : skip + limit]]

    def update_user(self, user_id: int, user_in: UserUpdate) -> Optional[UserResponse]:
        for i, user in enumerate(_users_db):
            if user["id"] == user_id:
                update_data = user_in.model_dump(exclude_unset=True)
                if "password" in update_data:
                    update_data["hashed_password"] = self.hash_password(
                        update_data.pop("password")
                    )
                _users_db[i].update(update_data)
                return UserResponse(**_users_db[i])
        return None

    def delete_user(self, user_id: int) -> bool:
        for i, user in enumerate(_users_db):
            if user["id"] == user_id:
                _users_db.pop(i)
                return True
        return False
