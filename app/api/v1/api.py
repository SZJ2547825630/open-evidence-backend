"""
API v1 路由汇总
"""
from fastapi import APIRouter
from app.api.v1.endpoints import users, auth, evidence, vector_store, pubmed, clinical, public

api_router = APIRouter()

# 注册各个端点路由
api_router.include_router(auth.router, prefix="/auth", tags=["认证"])
api_router.include_router(users.router, prefix="/users", tags=["用户"])
api_router.include_router(evidence.router, prefix="/evidence", tags=["证据相关服务"])
api_router.include_router(vector_store.router, prefix="/vector-store", tags=["向量库管理"])
api_router.include_router(pubmed.router, prefix="/pubmed", tags=["PubMed相关服务"])
api_router.include_router(clinical.router, prefix="/clinical", tags=["临床版服务"])
api_router.include_router(public.router, prefix="/public", tags=["大众版服务"])

