"""大众版Agent配置：MongoDB 用户画像"""
import os
from dataclasses import dataclass


@dataclass
class MongoDBConfig:
    uri: str = "mongodb://localhost:27017"
    database: str = "hyper_optimized"
    collection: str = "user_profiles"

    @classmethod
    def from_env(cls) -> "MongoDBConfig":
        return cls(
            uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
            database=os.getenv("MONGODB_DATABASE", "hyper_optimized"),
            collection=os.getenv("MONGODB_PROFILES_COLLECTION", "user_profiles"),
        )
