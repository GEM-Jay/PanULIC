# ./utils/pano_prompt.py
import json
import os

class PanoPromptDB:
    """全景图描述性 Prompt 数据库"""
    def __init__(self, json_path: str):
        with open(json_path, "r", encoding="utf-8") as f:
            self.db = json.load(f)
        # 统一成绝对路径
        self.db = {
            os.path.abspath(k): v
            for k, v in self.db.items()
        }

    def get_full_prompt(self, img_path: str) -> str:
        """
        获取完整的描述性 prompt（逗号分隔的短语列表）
        返回: "phrase1, phrase2, phrase3, ..."
        如果找不到就返回空字符串
        """
        key = os.path.abspath(img_path)
        item = self.db.get(key)
        if item is None:
            return ""
        
        return item.get("full_prompt", "")
    
    def get_phrases(self, img_path: str) -> list:
        """
        获取短语列表（用于分析）
        返回: ["phrase1", "phrase2", ...]
        """
        key = os.path.abspath(img_path)
        item = self.db.get(key)
        if item is None:
            return []
        
        return item.get("phrases", [])

