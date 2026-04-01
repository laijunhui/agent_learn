from typing import List, Optional
from datetime import datetime

from app.schemas.item import ItemCreate, ItemUpdate, ItemResponse

# 内存存储 (生产环境应使用数据库)
_items_db: List[dict] = []


class ItemService:
    """物品服务"""

    def create_item(self, item_in: ItemCreate) -> ItemResponse:
        item_dict = {
            "id": len(_items_db) + 1,
            "name": item_in.name,
            "description": item_in.description,
            "owner_id": item_in.owner_id,
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow(),
        }
        _items_db.append(item_dict)
        return ItemResponse(**item_dict)

    def get_item(self, item_id: int) -> Optional[ItemResponse]:
        for item in _items_db:
            if item["id"] == item_id:
                return ItemResponse(**item)
        return None

    def list_items(self, skip: int = 0, limit: int = 100) -> List[ItemResponse]:
        return [ItemResponse(**item) for item in _items_db[skip : skip + limit]]
