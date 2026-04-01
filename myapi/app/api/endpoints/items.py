from fastapi import APIRouter, HTTPException, Depends
from typing import List

from app.schemas.item import ItemCreate, ItemUpdate, ItemResponse
from app.services.item_service import ItemService

router = APIRouter()


def get_item_service() -> ItemService:
    return ItemService()


@router.post("/", response_model=ItemResponse, status_code=201)
def create_item(
    item_in: ItemCreate,
    service: ItemService = Depends(get_item_service),
):
    """创建物品"""
    return service.create_item(item_in)


@router.get("/{item_id}", response_model=ItemResponse)
def get_item(
    item_id: int,
    service: ItemService = Depends(get_item_service),
):
    """获取物品"""
    item = service.get_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")
    return item


@router.get("/", response_model=List[ItemResponse])
def list_items(
    skip: int = 0,
    limit: int = 100,
    service: ItemService = Depends(get_item_service),
):
    """获取物品列表"""
    return service.list_items(skip=skip, limit=limit)
